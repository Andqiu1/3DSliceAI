/* "Real or game?": a photograph beside a picture from the village game. Which one is real, and what gave the game away?
 * The pictures and their list come from scripts/make_real_or_game.py. Results stay in this browser (localStorage). */
(function () {
  "use strict";
  const $ = (id) => document.getElementById(id), FOLDER = "assets/real/", KEEP = "real-or-game";
  const REASONS = ["colour", "light and shadow", "too clean", "too even", "blurry", "shape of the stones", "joints and edges"];
  let pairs = [], rounds = [], at = 0, phase = "load";

  const pick = (a) => a[Math.floor(Math.random() * a.length)];
  function shuffle(a) { for (let i = a.length - 1; i > 0; i--) { const j = Math.floor(Math.random() * (i + 1)); [a[i], a[j]] = [a[j], a[i]]; } return a; }
  function kept() { try { return JSON.parse(localStorage.getItem(KEEP)) || {}; } catch (e) { return {}; } }
  function keep(all) { try { localStorage.setItem(KEEP, JSON.stringify(all)); } catch (e) { /* private window: this game still counts */ } }
  function load(src) { return new Promise((ok, no) => { const im = new Image(); im.onload = () => ok(src); im.onerror = () => no(new Error("could not load " + src)); im.src = src; }); }

  /* Each material once. A second time round, pictures that were not shown the time before come first. */
  let last = new Set();
  function deal() {
    const fresh = (list) => { const other = list.filter((f) => !last.has(f)); return pick(other.length ? other : list); };
    rounds = shuffle(pairs.slice()).map((p) => ({ material: p.material, real: fresh(p.real), game: fresh(p.game), realLeft: Math.random() < 0.5, ok: null, why: [] }));
    last = new Set(rounds.flatMap((r) => [r.real, r.game]));
    at = 0;
  }

  async function show() {
    const r = rounds[at], sides = { L: r.realLeft ? r.real : r.game, R: r.realLeft ? r.game : r.real };
    phase = "load";
    $("rAfter").classList.remove("on");
    $("rVerdict").innerHTML = "&nbsp;"; $("rVerdict").className = "verdict";
    for (const s of ["L", "R"]) { $("r" + s).className = "pick shown waiting"; $("r" + s).disabled = true; $("r" + s + "tag").textContent = ""; $("r" + s + "tag").style.display = "none"; $("r" + s + "tag").className = "tag"; }
    $("rTitle").textContent = r.material[0].toUpperCase() + r.material.slice(1) + ": which one is real?";
    $("rTally").textContent = (at + 1) + " of " + rounds.length;
    try { await Promise.all([load(FOLDER + sides.L), load(FOLDER + sides.R)]); }
    catch (e) { $("rTitle").textContent = "A picture could not be loaded. Please reload the page."; return; }
    for (const s of ["L", "R"]) { $("r" + s + "img").src = FOLDER + sides[s]; $("r" + s).classList.remove("waiting"); $("r" + s).disabled = false; }
    phase = "ask";
  }

  function answer(side) {
    if (phase !== "ask") return;
    phase = "why";
    const r = rounds[at], real = r.realLeft ? "L" : "R";
    r.ok = side === real;
    for (const s of ["L", "R"]) {
      const b = $("r" + s), t = $("r" + s + "tag");
      b.disabled = true;
      if (s === real) b.classList.add("right"); else if (s === side) b.classList.add("wrong");
      t.textContent = s === real ? "photograph" : "from the game"; t.className = "tag " + (s === real ? "photo" : "gen"); t.style.display = "";
    }
    $("rVerdict").textContent = r.ok ? "Right." : "No, that one is from the game."; $("rVerdict").className = "verdict " + (r.ok ? "ok" : "no");
    for (const i of $("rWhy").querySelectorAll("input")) i.checked = false;
    $("rNext").textContent = at + 1 < rounds.length ? "Next" : "See the result";
    $("rAfter").classList.add("on"); $("rNext").focus({ preventScroll: true });
  }

  function next() {
    if (phase !== "why") return;
    rounds[at].why = [...$("rWhy").querySelectorAll("input:checked")].map((i) => i.value);
    if (++at < rounds.length) show(); else end();
  }

  /* What was ticked for a material in all rounds, most often first. */
  const reasons = (m) => Object.entries(m.why || {}).sort((a, b) => b[1] - a[1]).map(([w, n]) => w + (n > 1 ? " (" + n + ")" : "")).join(", ");

  function end() {
    phase = "end";
    const all = kept();
    for (const r of rounds) {
      const m = all[r.material] = all[r.material] || { right: 0, seen: 0, why: {} };
      m.seen++; if (r.ok) m.right++;
      for (const w of r.why) m.why[w] = (m.why[w] || 0) + 1;
    }
    keep(all);
    const score = rounds.filter((r) => r.ok).length, n = rounds.length;
    $("rRound").hidden = true; $("rEnd").hidden = false;
    $("rScore").textContent = score + " of " + n + " right";
    $("rMeaning").textContent = score === n ? "The game does not fool you yet." : score > n / 2 ? "You see it most of the time." : "That is about what guessing gives.";
    const body = $("rTable"); body.textContent = "";
    for (const r of rounds) {
      const m = all[r.material], tr = document.createElement("tr");
      for (const [text, c] of [[r.material, ""], [r.ok ? "right" : "fooled", r.ok ? "ok" : "no"], [m.right + " of " + m.seen + " right", ""], [reasons(m) || "nothing ticked", ""]]) {
        const td = document.createElement("td"); td.textContent = text; td.className = c; tr.append(td);
      }
      body.append(tr);
    }
    $("rSaid").textContent = "";
    $("rAgain").focus({ preventScroll: true });
  }

  function again() { $("rEnd").hidden = true; $("rRound").hidden = false; deal(); show(); }

  async function copy() {
    const all = kept(), text = "Real or game?\n" + Object.entries(all).map(([name, m]) => name + ": " + m.right + " of " + m.seen + " right" + (reasons(m) ? "; looked fake: " + reasons(m) : "")).join("\n");
    try { await navigator.clipboard.writeText(text); $("rSaid").textContent = "Copied."; }
    catch (e) { $("rSaid").textContent = text; }
  }

  async function init() {
    for (const w of REASONS) {
      const l = document.createElement("label"), i = document.createElement("input"), s = document.createElement("span");
      i.type = "checkbox"; i.value = w; s.textContent = w; l.append(i, s); $("rWhy").append(l);
    }
    $("rL").addEventListener("click", () => answer("L"));
    $("rR").addEventListener("click", () => answer("R"));
    $("rNext").addEventListener("click", next);
    $("rAgain").addEventListener("click", again);
    $("rCopy").addEventListener("click", copy);
    $("rForget").addEventListener("click", () => { try { localStorage.removeItem(KEEP); } catch (e) { /* nothing kept */ } $("rSaid").textContent = "Forgotten."; });
    addEventListener("keydown", (e) => {
      if (e.metaKey || e.ctrlKey || e.altKey) return;
      if (phase === "ask" && (e.key === "ArrowLeft" || e.key === "ArrowRight")) { e.preventDefault(); answer(e.key === "ArrowLeft" ? "L" : "R"); }
      else if (phase === "why" && e.key === "Enter" && document.activeElement !== $("rNext")) { e.preventDefault(); next(); }
    });
    try {
      const got = await fetch(FOLDER + "pairs.json", { cache: "no-cache" });
      if (!got.ok) throw new Error(got.status);
      pairs = await got.json();
    } catch (e) { $("rTitle").textContent = "The list of pictures could not be loaded. Please reload the page."; return; }
    deal(); show();
  }
  init();
})();
