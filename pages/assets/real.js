/* "Real or game?": a photograph beside a picture that was made. Which one is real?
 * Most pairs are new: real-worker.js cuts a piece out of a scanned photograph, has the village's network make a piece of the same
 * material, and lights both from the same side. Every fourth pair shows a wall of the village game from
 * scripts/make_real_or_game.py instead, as do the first ones while the network starts, and all of them where it cannot run.
 * The next pair follows by itself. Every answer is stored in this browser with how both pictures were made, for training later. */
(function () {
  "use strict";
  const $ = (id) => document.getElementById(id), FOLDER = "assets/real/", KEEP = "real-or-game-answers";
  const SHOW = 500;                 // ms the answer is shown before the next pair
  const ROUNDS = 20, STOCK = 3, SEND = 50;     // pairs in a game; new pairs kept ready; answers that fit into one link to GitHub
  const ISSUE = "https://github.com/Andqiu1/3DSliceAI/issues/new";
  let pairs = [], live = null, stock = [], walls = [], seen = {}, rounds = [], phase = "load", since = 0, memory = null;

  function shuffle(a) { for (let i = a.length - 1; i > 0; i--) { const j = Math.floor(Math.random() * (i + 1)); [a[i], a[j]] = [a[j], a[i]]; } return a; }
  /* who: a random word that keeps one browser's answers apart from another's. sent: how many answers went to GitHub. */
  function kept() {
    if (!memory) {
      try { memory = JSON.parse(localStorage.getItem(KEEP)); } catch (e) { /* private window: kept until the page is closed */ }
      if (!memory || !Array.isArray(memory.answers)) memory = { who: Math.random().toString(36).slice(2, 8), sent: 0, answers: [] };
    }
    return memory;
  }
  function keep() { try { localStorage.setItem(KEEP, JSON.stringify(kept())); return true; } catch (e) { return false; } }
  function load(name) { return new Promise((ok, no) => { const im = new Image(); im.onload = () => ok(im.src); im.onerror = () => no(new Error("could not load " + name)); im.src = FOLDER + name.split("~").pop() + ".jpg"; }); }

  /* The worker that makes pictures. */
  let worker = null, calls = 0;
  const waiting = new Map();
  function work(recipes) {
    return new Promise((ok, no) => {
      if (!worker) {
        worker = new Worker("assets/real-worker.js?v=2");
        worker.onmessage = (e) => { const w = waiting.get(e.data.id); waiting.delete(e.data.id); if (e.data.error) w.no(new Error(e.data.error)); else w.ok(e.data.result); };
        worker.onerror = (e) => { for (const w of waiting.values()) w.no(new Error(e.message || "the worker did not start")); waiting.clear(); };
      }
      waiting.set(++calls, { ok, no });
      worker.postMessage({ id: calls, recipes });
    });
  }
  const any = (n) => Math.floor(Math.random() * n);
  const make = async (r) => (await work([r.real, r.made])).map((blob) => URL.createObjectURL(blob));

  /* A new pair: a random place in the photograph, a random seed and place for the network, one sun for both. */
  function fresh(m) {
    const sun = "~" + (any(131) - 65) + "~" + (30 + any(26));
    return { material: m.name, live: true, real: "photo~" + m.scan + "~" + any(1024) + "~" + any(1024) + sun,
      made: "net." + live.model + "~" + m.net + "~" + (1 + any(9999)) + "~" + 4 * any(25000) + "~" + 4 * any(25000) + sun };
  }
  /* What was judged least comes first, so that every material and every picture gets about as many answers. */
  const count = (n) => seen[n] || 0;
  function note(r) { for (const k of r.made.startsWith("net") ? [r.material] : [r.made, r.real]) seen[k] = count(k) + 1; }
  function least(list, cost) { let best = 0; for (let i = 1; i < list.length; i++) if (cost(list[i]) < cost(list[best])) best = i; return best; }
  /* Keeps a few new pairs in the making, one after the other. */
  function refill() {
    while (live && stock.length < STOCK) {
      const last = stock.length ? stock[stock.length - 1].material : "", m = shuffle(live.materials.slice()), r = fresh(m[least(m, (x) => count(x.name) + (x.name === last ? 1000 : 0))]);
      note(r);
      r.done = false;
      r.ready = make(r).then((urls) => { r.done = true; return urls; });
      r.ready.catch(() => { /* told when it is that pair's turn */ });
      stock.push(r);
    }
  }
  function wall() {
    if (!walls.length) walls = shuffle(pairs.flatMap((p) => p.game.flatMap((game) => p.real.map((real) => ({ material: p.material, live: false, real: "sunlit~" + real, made: "game~" + game })))));
    if (!walls.length) return null;
    const last = rounds[rounds.length - 1] || {};
    const r = walls.splice(least(walls, (w) => 2 * count(w.made) + count(w.real) + (w.made === last.made || w.real === last.real ? 1000 : 0) + (w.material === last.material ? 0.5 : 0)), 1)[0];
    note(r);
    r.ready = Promise.all([load(r.real), load(r.made)]);
    return r;
  }
  /* A new pair, except every fourth time and as long as none has ever been finished. */
  function next() {
    const r = stock.length && (rounds.length % 4 !== 3 || !pairs.length) && (started || stock[0].done || !pairs.length) ? stock.shift() : wall() || stock.shift();
    if (r && r.live) started = true;
    refill();
    return r;
  }
  let started = false;

  async function show() {
    phase = "load";
    const r = next();
    if (!r) { $("rTitle").textContent = "The pictures could not be loaded. Please reload the page."; return; }
    const slow = setTimeout(() => { $("rTitle").textContent = "Making two new pictures"; }, 300);
    let real, made;
    try { [real, made] = await r.ready; }
    catch (e) {
      clearTimeout(slow);
      if (!r.live) { $("rTitle").textContent = "A picture could not be loaded. Please reload the page."; return; }
      console.warn("The network does not run here, so only pictures from the game are shown.", e);
      live = null; stock = [];
      return show();
    }
    clearTimeout(slow);
    r.left = Math.random() < 0.5 ? "real" : "made";
    rounds.push(r);
    $("rTitle").textContent = r.material[0].toUpperCase() + r.material.slice(1) + ": which one is real?";
    $("rTally").textContent = rounds.length + " of " + ROUNDS;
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
    if (phase !== "ask" || ms < 150) return;               // the second click of a double click is not an answer to the next pair
    phase = "shown";
    const r = rounds[rounds.length - 1], real = r.left === "real" ? "L" : "R";
    r.ok = side === real;
    kept().answers.push({ time: new Date().toISOString(), material: r.material, real: r.real, made: r.made, left: r.left, picked: r.ok ? "real" : "made", ms });
    r.stored = keep();
    for (const s of ["L", "R"]) {
      const b = $("r" + s), t = $("r" + s + "tag");
      b.disabled = true;
      if (s === real) b.classList.add("right"); else if (s === side) b.classList.add("wrong");
      t.textContent = s === real ? "photograph" : r.live ? "made by the network" : "from the game"; t.className = "tag " + (s === real ? "photo" : "gen"); t.style.display = "";
    }
    $("rVerdict").textContent = r.ok ? "Right." : r.live ? "No, the network made that one." : "No, that one is from the game."; $("rVerdict").className = "verdict " + (r.ok ? "ok" : "no");
    setTimeout(() => {
      if (r.live) for (const s of ["L", "R"]) { const old = $("r" + s + "img").src; setTimeout(() => URL.revokeObjectURL(old), 5000); }
      if (rounds.length < ROUNDS) show(); else end();
    }, SHOW);
  }

  function end() {
    phase = "end";
    const score = rounds.filter((r) => r.ok).length, n = rounds.length, all = kept().answers;
    $("rRound").hidden = true; $("rEnd").hidden = false;
    $("rScore").textContent = score + " of " + n + " right";
    $("rMeaning").textContent = score === n ? "The made pictures do not fool you yet." : score >= 0.7 * n ? "You see it most of the time." : score > 0.3 * n ? "That is close to guessing, which gives about half." : "The made pictures looked more real to you than the photographs.";
    const body = $("rTable"); body.textContent = "";
    const label = (r) => r.material + (r.made.startsWith("net") ? "" : " (in the game)");
    for (const name of [...new Set(rounds.map(label))].sort()) {
      const now = rounds.filter((r) => label(r) === name), ever = all.filter((a) => label(a) === name), tr = document.createElement("tr");
      const right = (list, ok) => list.filter(ok).length + " of " + list.length + " right";
      const typical = ever.map((a) => a.ms).sort((a, b) => a - b)[Math.floor(ever.length / 2)];
      for (const text of [name, right(now, (r) => r.ok), right(ever, (a) => a.picked === "real"), (typical / 1000).toFixed(1) + " s"]) {
        const td = document.createElement("td"); td.textContent = text; tr.append(td);
      }
      body.append(tr);
    }
    told(rounds.every((r) => r.stored) ? "" : "This browser does not let the page store anything. Save your answers as a file before you close it.");
    $("rAgain").focus({ preventScroll: true });
  }
  function told(text) {
    const all = kept();
    $("rStored").textContent = all.answers.length + (all.answers.length === 1 ? " answer" : " answers") + " stored in this browser, " + (all.answers.length - all.sent) + " not sent yet.";
    $("rSend").disabled = all.sent >= all.answers.length;
    $("rSave").disabled = $("rForget").disabled = !all.answers.length;
    $("rSaid").textContent = text;
  }

  function again() { $("rEnd").hidden = true; $("rRound").hidden = false; rounds = []; show(); }

  function save() {
    const link = document.createElement("a"), all = kept();
    link.href = URL.createObjectURL(new Blob([JSON.stringify({ format: 2, who: all.who, answers: all.answers, earlier: earlier() }, null, 1)], { type: "application/json" }));
    link.download = "real-or-game-" + all.who + ".json";
    link.click();
    setTimeout(() => URL.revokeObjectURL(link.href), 10000);
    told("Saved as " + link.download + ".");
  }
  /* Rounds from the first days of this page, which were kept in another way. */
  function earlier() { try { return JSON.parse(localStorage.getItem("real-or-game")) || undefined; } catch (e) { return undefined; } }
  /* A static page has no place of its own to put answers, so they go into an issue, which the visitor looks at and submits. */
  function send() {
    const all = kept(), part = all.answers.slice(all.sent, all.sent + SEND);
    const lines = part.map((a) => [Math.round(Date.parse(a.time) / 1000), a.real, a.made, a.left, a.picked, a.ms].join(","));
    const body = "Answers from the page \"Real or game?\", format 2, from browser " + all.who + ".\n\n```\ntime,real,made,left,picked,ms\n" + lines.join("\n") + "\n```\n";
    if (!window.open(ISSUE + "?title=" + encodeURIComponent("Real or game: " + part.length + " answers") + "&body=" + encodeURIComponent(body), "_blank")) { told("The browser blocked the new tab. Allow it for this page, or save the answers as a file."); return; }
    all.sent += part.length; keep();
    told("GitHub opens with " + part.length + " answers filled in. They are sent once you submit the issue there.");
  }

  async function init() {
    $("rL").addEventListener("click", () => answer("L"));
    $("rR").addEventListener("click", () => answer("R"));
    $("rAgain").addEventListener("click", again);
    $("rSave").addEventListener("click", save);
    $("rSend").addEventListener("click", send);
    $("rForget").addEventListener("click", () => { if (confirm("Delete all answers stored in this browser?")) { memory.answers = []; memory.sent = 0; keep(); told("Deleted."); } });
    addEventListener("keydown", (e) => {
      if (e.metaKey || e.ctrlKey || e.altKey || e.repeat || phase !== "ask") return;
      if (e.key === "ArrowLeft" || e.key === "ArrowRight") { e.preventDefault(); answer(e.key === "ArrowLeft" ? "L" : "R"); }
    });
    for (const a of kept().answers) note(a);
    work(null).then((got) => { live = got; refill(); if (!pairs.length && loaded) show(); }, (e) => { console.warn("The network does not run here, so only pictures from the game are shown.", e); if (!pairs.length && loaded) show(); });
    pairs = await fetch(FOLDER + "pairs.json", { cache: "no-cache" }).then((got) => (got.ok ? got.json() : [])).catch(() => []);
    loaded = true;
    if (pairs.length) show();
  }
  let loaded = false;
  init();
})();
