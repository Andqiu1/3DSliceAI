/* Architecture page: contents highlight, table-to-diagram highlight, and two exact-integer widgets.
 *
 *  - the hash widget is a BigInt port of texsynth.noise.noise_field (one value);
 *  - the halo widget is a BigInt port of Generator.in_range, out_range and stage_windows for run L.
 * No dependencies. */
(function () {
  "use strict";
  const $ = (s, r) => (r || document).querySelector(s);
  const $$ = (s, r) => Array.from((r || document).querySelectorAll(s));

  /* ------------------------------------------------------------ contents: highlight the section in view */
  const links = $$(".toc a");
  const byId = new Map(links.map((a) => [a.getAttribute("href").slice(1), a]));
  const secs = $$("main section[id]");
  let tick = false;
  const spy = () => {
    tick = false;
    const line = window.innerHeight * 0.3;
    const atEnd = window.innerHeight + window.scrollY >= document.documentElement.scrollHeight - 4;
    let cur = secs[0];
    secs.forEach((s) => { if (s.getBoundingClientRect().top <= line) cur = s; });
    if (atEnd) cur = secs[secs.length - 1];
    links.forEach((a) => a.classList.toggle("on", a === byId.get(cur.id)));
  };
  window.addEventListener("scroll", () => { if (!tick) { tick = true; requestAnimationFrame(spy); } }, { passive: true });
  spy();
  $$(".mtoc a").forEach((a) => a.addEventListener("click", () => { const d = $(".mtoc"); if (d) d.open = false; }));

  /* ------------------------------------------------------------ table rows light up their layers in Fig. 5 */
  const svg = $("#genSvg");
  if (svg) {
    const on = (key) => {
      svg.classList.add("dim");
      $$("[data-b]", svg).forEach((el) => el.classList.toggle("on", el.dataset.b === key));
    };
    const off = () => { svg.classList.remove("dim"); $$("[data-b]", svg).forEach((el) => el.classList.remove("on")); };
    $$("#genTable tbody tr[data-b]").forEach((tr) => {
      tr.addEventListener("mouseenter", () => on(tr.dataset.b));
      tr.addEventListener("mouseleave", off);
    });
  }

  /* ------------------------------------------------------------ 64-bit hash, as noise.py */
  const MASK = (1n << 64n) - 1n;
  const GOLDEN = 0x9E3779B97F4A7C15n, CX = 0xD6E8FEB86659FD93n, CY = 0xA0761D6478BD642Fn;
  const mix = (z) => {
    z = ((z ^ (z >> 30n)) * 0xBF58476D1CE4E5B9n) & MASK;
    z = ((z ^ (z >> 27n)) * 0x94D049BB133111EBn) & MASK;
    return z ^ (z >> 31n);
  };
  const u64 = (v) => BigInt.asUintN(64, v);
  const SQRT3 = Math.fround(Math.sqrt(3));
  function noise(seed, x, y, level, channel) {
    const base = mix((u64(seed) + ((GOLDEN * u64(level + 1n)) & MASK)) & MASK);
    const hx = mix(base ^ mix((u64(x) * GOLDEN + CX) & MASK));
    const hy = mix((base + mix((u64(y) * GOLDEN + CY) & MASK)) & MASK);
    const cell = mix(hy ^ ((hx * CX) & MASK));
    const h = mix((cell + ((u64(channel + 1n) * GOLDEN) & MASK)) & MASK);
    const u = Number(h >> 40n) / 16777216;               // top 24 bits: exact in float32
    return { hex: h.toString(16).padStart(16, "0"), value: Math.fround(Math.fround(u * 2 - 1) * SQRT3) };
  }
  const fmt = (v) => (Object.is(v, -0) ? "0" : v.toPrecision(9).replace(/\.?0+$/, ""));
  function big(text) {                                    // whole numbers, optional sign, commas and spaces allowed
    const t = String(text).replace(/[,\s_]/g, "");
    if (!/^[+-]?\d+$/.test(t)) throw new Error("whole numbers only");
    return BigInt(t);
  }

  // Values printed by the Python code (texsynth.noise.noise_field), float32 shown exactly.
  const REF = [
    [1234n, 1000000n, 0n, 0n, 0n, -1.1581193208694458],
    [1234n, 1099511627776n, -7n, 0n, 3n, 1.2394394874572754],
    [99n, -123456789n, 987654321n, 2n, 15n, 0.9845328330993652],
    [1234n, 1125899906842624n, 1125899906842624n, 603n, 0n, -0.4063955843448639],
  ];
  const hRef = $("#hRef");
  if (hRef) {
    let ok = 0;
    hRef.innerHTML = REF.map(([seed, x, y, level, ch, py]) => {
      const mine = noise(seed, x, y, level, ch).value;
      const same = mine === Math.fround(py);
      ok += same;
      return `<tr><td class="n">${seed}</td><td class="n">${x.toLocaleString("en-US")}</td><td class="n">${y.toLocaleString("en-US")}</td>` +
        `<td class="n">${level}</td><td class="n">${ch}</td><td class="n">${fmt(py)}</td><td class="n">${fmt(mine)}</td>` +
        `<td class="${same ? "ok" : "bad"}">${same ? "identical" : "differs"}</td></tr>`;
    }).join("");
    hRef.dataset.ok = ok;
  }
  const hIds = ["hSeed", "hX", "hY", "hL", "hC"];
  function hashNow() {
    const hex = $("#hHex"), val = $("#hVal");
    if (!hex) return;
    try {
      const [s, x, y, l, c] = hIds.map((id) => big($("#" + id).value));
      if (l < 0n || c < 0n) throw new Error("level and channel are not negative");
      const r = noise(s, x, y, l, c);
      hex.textContent = "0x" + r.hex; val.textContent = fmt(r.value);
      hex.classList.remove("bad"); val.classList.remove("bad");
    } catch (e) {
      hex.textContent = val.textContent = e.message; hex.classList.add("bad"); val.classList.add("bad");
    }
  }
  hIds.forEach((id) => { const el = $("#" + id); if (el) el.addEventListener("input", hashNow); });
  hashNow();

  /* ------------------------------------------------------------ halo: in_range / out_range / stage_windows of run L */
  // Forward order of the generator: stage 0 convolutions, then (x2, blur) and the next stage's convolutions.
  const OPS = [1, 2, 4, 1, "u", 1, 1, 2, 1, "u", 1, 1, 1];
  const N_IN = 62, N_STAGE = 18, STRIDE = 4;
  const floor2 = (a) => (a >= 0n ? a / 2n : -((-a + 1n) / 2n));
  const ceil2 = (b) => -floor2(-b);
  function inRange(a, b) {
    for (let i = OPS.length - 1; i >= 0; i--) {
      const o = OPS[i];
      if (o === "u") { a = floor2(a); b = ceil2(b); } else { a -= BigInt(o); b += BigInt(o); }
    }
    return [a, b];
  }
  function outRange(a, b) {
    for (const o of OPS) { if (o === "u") { a *= 2n; b *= 2n; } else { a += BigInt(o); b -= BigInt(o); } }
    return [a, b];
  }
  function stageWindows(a, b) {
    const out = [];
    OPS.forEach((o, i) => {
      if (o === "u") { a *= 2n; b *= 2n; } else { a += BigInt(o); b -= BigInt(o); }
      if (i > 0 && OPS[i - 1] === "u") out.push([a, b]);
    });
    return out;
  }
  const n = (v) => v.toLocaleString("en-US");
  const rOut = $("#rOut");
  function haloNow() {
    if (!rOut) return;
    try {
      const x = big($("#rX").value), y = big($("#rY").value);
      const w = big($("#rW").value), h = big($("#rH").value);
      if (w < 1n || h < 1n || w > 100000n || h > 100000n) throw new Error("width and height: 1 to 100,000 px");
      const [ax0, ax1] = inRange(x, x + w), [ay0, ay1] = inRange(y, y + h);
      const [ox0, ox1] = outRange(ax0, ax1), [oy0, oy1] = outRange(ay0, ay1);
      const covered = ox0 <= x && x + w <= ox1 && oy0 <= y && y + h <= oy1;
      const cw = ax1 - ax0, ch = ay1 - ay0;
      const sx = stageWindows(ax0, ax1), sy = stageWindows(ay0, ay1);
      const cells0 = cw * ch;
      const cells1 = (sx[0][1] - sx[0][0]) * (sy[0][1] - sy[0][0]);
      const cells2 = (sx[1][1] - sx[1][0]) * (sy[1][1] - sy[1][0]);
      const values = cells0 * BigInt(N_IN) + (cells1 + cells2) * BigInt(N_STAGE);
      const ratio = Number(cw * ch * 16n) / Number(w * h);
      const card = (k, v, cls) => `<div><small>${k}</small><span class="${cls || ""}">${v}</span></div>`;
      rOut.innerHTML =
        card("Noise window, x", `[${n(ax0)}, ${n(ax1)})`) +
        card("Noise window, y", `[${n(ay0)}, ${n(ay1)})`) +
        card("Size", `${n(cw)} × ${n(ch)} cells = ${n(cw * 4n)} × ${n(ch * 4n)} px`) +
        card("Against the region", `${ratio.toFixed(2)} × its area`) +
        card("Stage 1 and 2 windows", `${n(sx[0][1] - sx[0][0])} × ${n(sy[0][1] - sy[0][0])} and ${n(sx[1][1] - sx[1][0])} × ${n(sy[1][1] - sy[1][0])} cells`) +
        card("Noise values hashed", n(values)) +
        card("Pixels the pass produces", `${n(ox1 - ox0)} × ${n(oy1 - oy0)}`, covered ? "ok" : "bad") +
        card("Covers the region", covered ? "yes" : "no", covered ? "ok" : "bad");
    } catch (e) {
      rOut.innerHTML = `<div><small>Input</small><span class="bad">${e.message}</span></div>`;
    }
  }
  ["rX", "rY", "rW", "rH"].forEach((id) => { const el = $("#" + id); if (el) el.addEventListener("input", haloNow); });
  haloNow();

  // COMPACT:START  regular / compact view, and presenter notes
  (function () {
    const body = document.body;
    const KEY = "arch-mode", NK = "arch-notes";
    const get = (k) => { try { return localStorage.getItem(k); } catch (e) { return null; } };
    const put = (k, v) => { try { localStorage.setItem(k, v); } catch (e) { /* private mode */ } };
    const params = new URLSearchParams(location.search);
    const setMode = (m, keep) => {
      body.dataset.mode = m;
      document.querySelectorAll(".seg button").forEach((b) => b.setAttribute("aria-pressed", String(b.dataset.mode === m)));
      if (!keep) {
        put(KEY, m);
        const u = new URL(location.href);
        if (m === "compact") u.searchParams.set("mode", "compact"); else u.searchParams.delete("mode");
        history.replaceState(null, "", u);
        window.scrollTo(0, 0);
      }
    };
    const setNotes = (on) => {
      body.classList.toggle("notes-on", on);
      const b = document.getElementById("notesBtn");
      if (b) b.setAttribute("aria-pressed", String(on));
      put(NK, on ? "1" : "0");
    };
    document.querySelectorAll(".seg button").forEach((b) => b.addEventListener("click", () => setMode(b.dataset.mode)));
    const nb = document.getElementById("notesBtn");
    if (nb) nb.addEventListener("click", () => setNotes(!body.classList.contains("notes-on")));
    document.addEventListener("keydown", (e) => {
      if (e.metaKey || e.ctrlKey || e.altKey || /INPUT|TEXTAREA|SELECT/.test((e.target.tagName || ""))) return;
      if (e.key === "n" || e.key === "N") { if (body.dataset.mode === "compact") setNotes(!body.classList.contains("notes-on")); }
      if (e.key === "c" || e.key === "C") setMode(body.dataset.mode === "compact" ? "regular" : "compact");
    });
    const first = params.get("mode") || get(KEY) || "regular";
    setMode(first === "compact" ? "compact" : "regular", true);
    setNotes(params.get("notes") === "1" || (params.get("notes") === null && get(NK) === "1"));
  })();
  // COMPACT:END

  // For tests: expose the windows so the page can be checked against Python.
  window.ArchCheck = { noise, inRange, outRange, stageWindows };
})();
