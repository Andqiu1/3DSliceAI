/* "Real or game?": a photo beside a picture that was made. Which one is real? It goes on for as long as one likes.
 * Most pairs are new: real-worker.js cuts a piece out of a scanned photo, has a network make a piece of the same
 * material, and lights both from the same side. About every fourth pair shows a wall of the village game from
 * scripts/web/make_real_or_game.py instead, each of them once and never again. Where the network cannot run, there are only those.
 * The next pair follows by itself. Every answer is stored in this browser with how both pictures were made, for training later. */
(function () {
  "use strict";
  const $ = (id) => document.getElementById(id), FOLDER = "assets/real/", KEEP = "real-or-game-answers";
  const SHOW = 500, WRONG = 4000;   // ms the answer is on the screen before the next pair; after a wrong one there is time to look, and a click or a key goes on
  const STOCK = 8, SEND = 45;       // pairs kept ready; answers that fit into one link to GitHub
  const ISSUE = "https://github.com/Andqiu1/3DSliceAI/issues/new";
  let pairs = [], live = null, stock = [], now = null, phase = "load", goOn = null, shown = 0, since = 0, memory = null, stored = true, turns = 0, nothing = false, failed = 0;
  const seen = {};                  // how often a material or a picture was shown
  const cuts = {};                  // where pieces were cut out of each scan

  function shuffle(a) { for (let i = a.length - 1; i > 0; i--) { const j = Math.floor(Math.random() * (i + 1)); [a[i], a[j]] = [a[j], a[i]]; } return a; }
  const any = (n) => Math.floor(Math.random() * n), pick = (a) => a[any(a.length)], count = (n) => seen[n] || 0;

  /* ---- what is kept. who: a random word that keeps one browser's answers apart from another's. sent: how many went to GitHub. */
  function kept() {
    if (!memory) {
      try { memory = JSON.parse(localStorage.getItem(KEEP)); } catch (e) { /* private window: kept until the page is closed */ }
      if (!memory || !Array.isArray(memory.answers)) memory = { who: Math.random().toString(36).slice(2, 8), sent: 0, answers: [] };
    }
    return memory;
  }
  function keep() { try { localStorage.setItem(KEEP, JSON.stringify(kept())); stored = true; } catch (e) { stored = false; } }
  /* Rounds from the first hours of this page, which were kept in another way. */
  function earlier() { try { return JSON.parse(localStorage.getItem("real-or-game")) || undefined; } catch (e) { return undefined; } }

  /* ---- pictures */
  function load(name) { return new Promise((ok, no) => { const im = new Image(); im.onload = () => ok(im.src); im.onerror = () => no(new Error("could not load " + name)); im.src = FOLDER + name.split("~").pop() + ".jpg"; }); }
  let worker = null, calls = 0;
  const waiting = new Map();
  function work(recipes) {
    return new Promise((ok, no) => {
      if (!worker) {
        worker = new Worker("assets/real-worker.js?v=20261230a");
        worker.onmessage = (e) => { const w = waiting.get(e.data.id); waiting.delete(e.data.id); if (e.data.error) w.no(new Error(e.data.error)); else w.ok(e.data.result); };
        worker.onerror = (e) => { for (const w of waiting.values()) w.no(new Error(e.message || "the worker did not start")); waiting.clear(); };
      }
      waiting.set(++calls, { ok, no });
      worker.postMessage({ id: calls, recipes });
    });
  }
  const make = async (recipes) => Promise.all((await work(recipes)).map(async (blob) => { const im = new Image(); im.src = URL.createObjectURL(blob); await im.decode(); return im.src; }));
  /* Done once the browser has drawn what was just changed. */
  const drawn = () => new Promise((ok) => { setTimeout(ok, 1000); requestAnimationFrame(() => setTimeout(ok, 0)); });

  function note(r) {
    seen[r.made.startsWith("net") ? "net " + name(r.material) : r.made] = count(r.made.startsWith("net") ? "net " + name(r.material) : r.made) + 1;
    seen[r.real] = count(r.real) + 1;
    const [kind, scan, ...n] = r.real.split("~");
    if (kind === "scan" || kind === "photo") (cuts[scan] = cuts[scan] || []).push({ x: +n[0], y: +n[1], zoom: kind === "scan" ? +n[2] : 100, way: kind === "scan" ? +n[3] : 0 });
  }
  /* A piece of a scan far from the pieces shown before: another place, another zoom, or turned another way. */
  function cut(scan, zoom, free) {
    const past = (cuts[scan] || []).slice(-150), apart = (a, b) => { const d = Math.abs(a - b) % 1024; return Math.min(d, 1024 - d); };
    let best = null, far = -1;
    for (let i = 0; i < 40; i++) {
      const c = { x: any(1024), y: any(1024), zoom: Math.round(zoom), way: free ? any(8) : 4 * any(2) };
      const near = past.reduce((m, p) => Math.min(m, Math.hypot(apart(c.x, p.x), apart(c.y, p.y)) + 3 * Math.abs(c.zoom - p.zoom) + (c.way === p.way ? 0 : 260)), 1e9);
      if (near > far) { far = near; best = c; }
    }
    return "scan~" + scan + "~" + [best.x, best.y, best.zoom, best.way].join("~");
  }
  /* A new pair: another place in the photo, a random seed and place for the network, one zoom and one sun for both. */
  function fresh(m) {
    const sun = "~" + (any(131) - 65) + "~" + (30 + any(26)), zoom = 75 + any(26);
    return { material: m.name, live: true, real: cut(m.scan, zoom, m.free) + sun, made: "net." + m.model + "~" + m.net + "~" + (1 + any(9999)) + "~" + 4 * any(25000) + "~" + 4 * any(25000) + "~" + zoom + sun };
  }
  /* A wall of the game that was not shown yet; sun: whether the photo beside it is a new piece, lit here, or one that lies ready.
   * Without the network the walls come again, the least shown first. */
  function wall(sun) {
    const all = shuffle(pairs.flatMap((p) => p.game.map((game) => ({ material: p.material, made: "game~" + game, real: p.real })))), cost = (w) => count(w.made) + (now && now.material === w.material ? 0.5 : 0);
    const left = nothing ? all : all.filter((w) => !count(w.made));
    if (!left.length) return null;
    const w = left.reduce((a, b) => (cost(b) < cost(a) ? b : a)), r = { material: w.material, live: false, made: w.made };
    if (sun && live.walls[w.material]) {
      const s = pick(live.walls[w.material]);
      r.real = cut(s.scan, s.zoom, false) + "~" + (any(2) ? 50 : -50) + "~37";                       // the game's sun stands to one side as well
      r.ready = Promise.all([make([r.real]).then((u) => u[0]), load(r.made)]);
    } else {
      const photo = shuffle(w.real.slice()).reduce((a, b) => (count("sunlit~" + b) < count("sunlit~" + a) ? b : a));
      r.real = "sunlit~" + photo;
      r.ready = Promise.all([load(r.real), load(r.made)]);
    }
    return r;
  }
  /* Every fourth pair a wall, as long as there are new ones. Of the materials, what was shown least comes first, so that all get about as many answers. */
  function refill() {
    stock = stock.filter((x) => !x.bad);
    while (live && stock.length < STOCK) {
      const last = stock.length ? stock[stock.length - 1].material : now ? now.material : "", cost = (x) => count("net " + x.name) + (x.name === last ? 1000 : 0);
      let r = ++turns % 4 === 0 ? wall(true) : null;
      // The larger network takes four times as long, so its turn comes only while enough pairs are waiting.
      const able = stock.filter((x) => x.done).length > 3 ? live.materials : live.materials.filter((x) => x.model === live.materials[0].model);
      if (!r) { r = fresh(shuffle(able.slice()).reduce((a, b) => (cost(b) < cost(a) ? b : a))); r.ready = make([r.real, r.made]); }
      note(r);
      r.done = false;
      r.ready.then(() => { r.done = true; }, () => { r.bad = true; });       // a pair that failed gives up its place
      stock.push(r);
    }
  }
  /* The first pair that is finished. While none is, a wall that needs nothing made, so that nobody waits as long as there are any. */
  function next() {
    refill();
    const i = stock.findIndex((r) => r.done);
    if (i >= 0) return stock.splice(i, 1)[0];
    const r = wall(false);
    if (r) { note(r); return r; }
    return stock.shift() || null;
  }

  /* ---- the round */
  async function show() {
    phase = "load";
    const r = next();
    if (!r) {
      if (nothing) $("rTitle").textContent = "The pictures could not be loaded. Reload the page to try again.";
      else { $("rTitle").textContent = "Starting the network"; phase = "wait"; }
      return;
    }
    const slow = setTimeout(() => { $("rTitle").textContent = "Making two new pictures"; }, 300);
    let real, made;
    try { [real, made] = await r.ready; }
    catch (e) {
      clearTimeout(slow);
      console.warn("A pair could not be made.", e);
      if (r.live && failed >= 3) without(e);
      if (++failed > 5) { $("rTitle").textContent = "The pictures could not be loaded. Reload the page to try again."; return; }
      return show();
    }
    clearTimeout(slow);
    failed = 0;
    r.left = Math.random() < 0.5 ? "real" : "made";
    now = r;
    refill();
    $("rTitle").textContent = r.material[0].toUpperCase() + r.material.slice(1) + ": which one is the photo?";
    for (const s of ["L", "R"]) {
      $("r" + s + "img").src = (s === "L") === (r.left === "real") ? real : made;
      $("r" + s).className = "pick shown"; $("r" + s).disabled = false;
      $("r" + s + "tag").className = "tag"; $("r" + s + "tag").style.display = "none";
    }
    $("rVerdict").innerHTML = "&nbsp;"; $("rVerdict").className = "verdict";
    phase = "ask"; since = performance.now();
  }

  function answer(side) {
    const ms = Math.round(performance.now() - since);
    if (goOn) { if (ms - shown > 500) goOn(); return; }    // nor does it take the answer away again
    if (phase !== "ask" || ms < 150) return;               // the second click of a double click is not an answer to the next pair
    phase = "shown"; shown = ms;
    const r = now, real = r.left === "real" ? "L" : "R", ok = side === real;
    kept().answers.push({ time: new Date().toISOString(), material: r.material, real: r.real, made: r.made, left: r.left, picked: ok ? "real" : "made", ms });
    keep();
    for (const s of ["L", "R"]) {
      const b = $("r" + s), t = $("r" + s + "tag");
      if (s === real) b.classList.add("right"); else if (s === side) b.classList.add("wrong");
      t.textContent = s === real ? "photo" : r.live ? "made by the network" : "from the game"; t.className = "tag " + (s === real ? "photo" : "gen"); t.style.display = "";
    }
    $("rVerdict").textContent = ok ? "Right." : r.live ? "No, the network made that one." : "No, that one is from the game."; $("rVerdict").className = "verdict " + (ok ? "ok" : "no");
    drawn().then(() => { stats(""); const go = () => {
      clearTimeout(timer); goOn = null;
      const old = ["L", "R"].map((s) => $("r" + s + "img").src).filter((u) => u.startsWith("blob:"));
      setTimeout(() => old.forEach((u) => URL.revokeObjectURL(u)), 5000);
      show();
    }, timer = setTimeout(go, ok ? SHOW : WRONG); if (!ok) goOn = go; });
  }

  /* ---- the numbers beside it */
  const name = (material) => (material === "roof tiles" ? "clay roof tiles" : material);          // its name in the first answers
  const right = (list) => list.filter((a) => a.picked === "real").length;
  function share(list) { return list.length ? Math.round((100 * right(list)) / list.length) + "%" : "none yet"; }
  function meter(list) {
    const m = document.createElement("span"), i = document.createElement("i");
    m.className = "meter"; i.style.width = (100 * right(list)) / list.length + "%";
    m.title = right(list) + " of " + list.length + " right; the line marks half, which guessing gives";
    m.append(i);
    return m;
  }
  function stats(said) {
    const all = kept().answers, none = !all.length;
    $("sShare").textContent = none ? "0" : share(all);
    $("sOf").textContent = none ? "answers so far" : "right, of " + all.length + (all.length === 1 ? " answer" : " answers");
    $("sMeter").textContent = ""; if (!none) $("sMeter").append(meter(all));
    let row = 0;
    while (row < all.length && all[all.length - 1 - row].picked === "real") row++;
    const time = all.slice(-50).map((a) => a.ms).sort((a, b) => a - b)[Math.floor(Math.min(50, all.length) / 2)];
    $("sLast").textContent = share(all.slice(-20)); $("sRow").textContent = row; $("sTime").textContent = none ? "none yet" : (time / 1000).toFixed(1) + " s";
    $("sNet").textContent = share(all.filter((a) => a.made.startsWith("net"))); $("sGame").textContent = share(all.filter((a) => a.made.startsWith("game")));
    const box = $("sMaterials"); box.textContent = "";
    for (const m of [...new Set(all.map((a) => name(a.material)))].sort()) {
      const list = all.filter((a) => name(a.material) === m), li = document.createElement("li"), label = document.createElement("span"), of = document.createElement("span");
      label.textContent = m; of.className = "of"; of.textContent = right(list) + " of " + list.length;
      li.append(label, of, meter(list)); box.append(li);
    }
    $("sNone").hidden = !none;
    const left = all.length - kept().sent;
    $("rStored").textContent = none ? "" : all.length + " stored in this browser, " + (left ? left + " of them not filled into an issue yet." : "all filled into an issue on GitHub.");
    $("rAgain").hidden = !kept().last; $("rSend").disabled = left <= 0; $("rSave").disabled = $("rForget").disabled = none;
    $("rSaid").textContent = stored ? said : "This browser does not let the page store anything. Save your answers as a file before you close it.";
  }

  function save() {
    const link = document.createElement("a"), all = kept();
    link.href = URL.createObjectURL(new Blob([JSON.stringify({ format: 3, who: all.who, answers: all.answers, earlier: earlier() }, null, 1)], { type: "application/json" }));
    link.download = "real-or-game-" + all.who + ".json";
    link.click();
    setTimeout(() => URL.revokeObjectURL(link.href), 10000);
    stats("Saved as " + link.download + ".");
  }
  /* A static page has no place of its own to put answers, so they go into an issue, which the visitor looks at and submits. */
  function send() {
    const all = kept(), part = all.answers.slice(all.sent, all.sent + SEND);
    const lines = part.map((a) => [Math.round(Date.parse(a.time) / 1000), a.real, a.made, a.left, a.picked, a.ms].join(","));
    const body = "Answers from the page \"Real or game?\", format 3, from browser " + all.who + ".\n\n```\ntime,real,made,left,picked,ms\n" + lines.join("\n") + "\n```\n";
    if (!window.open(ISSUE + "?title=" + encodeURIComponent("Real or game: " + part.length + " answers") + "&body=" + encodeURIComponent(body), "_blank")) { stats("The browser blocked the new tab. Allow it for this page, or save the answers as a file."); return; }
    all.sent += part.length; all.last = part.length; keep();
    stats("GitHub opens with " + part.length + " answers filled in. They are sent once you submit the issue there. If you closed it, fill them in again.");
  }
  /* Whether the issue was submitted cannot be seen from here, so the last answers can be filled in a second time. */
  function again() { const all = kept(); all.sent -= all.last; all.last = 0; send(); }

  function without(e) {
    if (nothing) return;
    console.warn("The network does not run here, so only pictures from the game are shown.", e);
    nothing = true; live = null; stock = [];
    if (phase === "wait") show();
  }
  async function init() {
    $("rL").addEventListener("click", () => answer("L"));
    $("rR").addEventListener("click", () => answer("R"));
    $("rSave").addEventListener("click", save);
    $("rSend").addEventListener("click", send); $("rAgain").addEventListener("click", again);
    $("rForget").addEventListener("click", () => { if (confirm("Delete all answers stored in this browser?")) { memory.answers = []; memory.sent = memory.last = 0; keep(); stats("Deleted."); } });
    addEventListener("keydown", (e) => {
      if (e.metaKey || e.ctrlKey || e.altKey || e.repeat || (phase !== "ask" && !goOn)) return;
      if (e.key === "ArrowLeft" || e.key === "ArrowRight") { e.preventDefault(); answer(e.key === "ArrowLeft" ? "L" : "R"); }
    });
    for (const a of kept().answers) note(a);
    stats("");
    work(null).then((got) => { live = got; refill(); if (phase === "wait") show(); }, without);
    pairs = await fetch(FOLDER + "pairs.json", { cache: "no-cache" }).then((got) => (got.ok ? got.json() : [])).catch(() => []);
    show();
  }
  init();
})();
