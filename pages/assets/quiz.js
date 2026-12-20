/* Photo or generated? Each round pairs a random piece of a photo with a piece made by the network
 * at a random place, on this computer. Both go through the same JPEG step so compression is no clue. */
(function () {
  "use strict";
  const $ = (id) => document.getElementById(id);
  const SIZE = 256, JPEG = 0.92;
  const STEP = 800, GAP = 300;                 // ms: each countdown number, the blank between two pictures shown one after the other
  const TOGETHER_FROM = 1000;                  // from 1 s up, both pictures are shown at once; below that, one after the other
  const FILES = { soil: "soil", pine: "pine", dark_rock: "dark_rock", marble: "marble", osb: "osb", desert_sand: "desert_sand", carved_layer_stack: "carved_layer_stack" };
  const LABEL = { soil: "soil", pine: "pine", dark_rock: "dark rock", marble: "marble", osb: "wood board", desert_sand: "sand", carved_layer_stack: "carved stone" };

  const ROUNDS = Object.keys(FILES).length;   // one round per material, so nothing repeats
  let model = null, photos = {}, rounds = [], at = 0, score = 0, answered = false, phase = "idle", timers = [];

  const rand = (n) => Math.floor(Math.random() * n);
  function shuffle(a) { for (let i = a.length - 1; i > 0; i--) { const j = rand(i + 1); [a[i], a[j]] = [a[j], a[i]]; } return a; }
  const wait = () => new Promise((r) => setTimeout(r, 0));
  const later = (ms, fn) => timers.push(setTimeout(fn, ms));
  const stopTimers = () => { timers.forEach(clearTimeout); timers = []; };
  function loadImage(src) { return new Promise((ok, no) => { const im = new Image(); im.onload = () => ok(im); im.onerror = () => no(new Error("could not load " + src)); im.src = src; }); }
  function toJpeg(canvas) { return canvas.toDataURL("image/jpeg", JPEG); }

  function photoPatch(name) {
    const im = photos[name], c = document.createElement("canvas");
    c.width = c.height = SIZE;
    c.getContext("2d").drawImage(im, rand(im.width - SIZE + 1), rand(im.height - SIZE + 1), SIZE, SIZE, 0, 0, SIZE, SIZE);
    return toJpeg(c);
  }
  function generatedPatch(name) {
    model.setCode(name);
    const R = 1 << 30, x = rand(2 * R) - R, y = rand(2 * R) - R;
    const px = model.region(x, y, SIZE, SIZE), c = document.createElement("canvas");
    c.width = c.height = SIZE;
    c.getContext("2d").putImageData(new ImageData(px, SIZE, SIZE), 0, 0);
    return toJpeg(c);
  }

  /* each material once, in random order */
  const pickMaterials = () => shuffle(Object.keys(FILES));

  async function prepare() {
    $("qStartMsg").textContent = "Making " + ROUNDS + " pictures on your computer…";
    $("qBar").hidden = false; $("qBarFill").style.width = "0";
    $("qGo").disabled = true;
    rounds = []; at = 0; score = 0;
    const mats = pickMaterials();
    for (let i = 0; i < mats.length; i++) {
      await wait();
      const m = mats[i], photoLeft = Math.random() < 0.5;
      rounds.push({ mat: m, photoLeft, photo: photoPatch(m), gen: generatedPatch(m), picked: null, ok: null });
      $("qBarFill").style.width = ((i + 1) / mats.length * 100) + "%";
    }
    $("qStartMsg").textContent = "Ready.";
    $("qBar").hidden = true;
    $("qGo").disabled = false; $("qGo").focus();
  }

  const seconds = (ms) => ms / 1000 + (ms === 1000 ? " second" : " seconds");
  const chosen = () => +document.querySelector('input[name="qDur"]:checked').value;

  /* One round: 3, 2, 1, then the pictures, then the question. Up to 0.5 s the first picture is shown, then a short
   * blank, then the second, each for the chosen time. From 1 s up both are shown together for that time.
   * The left tile is "first" (or "left"), the right one "second" (or "right"); both stay hidden until you answer. */
  function showRound() {
    stopTimers();
    const r = rounds[at]; answered = false; phase = "count";
    const dur = r.dur = chosen(), together = dur >= TOGETHER_FROM, a = together ? "left" : "first", b = together ? "right" : "second";
    $("qTitle").textContent = "Round " + (at + 1) + " of " + ROUNDS;
    $("qTally").textContent = at ? score + " of " + at + " so far" : "";
    $("qLimg").src = r.photoLeft ? r.photo : r.gen;
    $("qRimg").src = r.photoLeft ? r.gen : r.photo;
    $("qLph").textContent = a; $("qRph").textContent = b;
    $("qL").setAttribute("aria-label", a + " picture"); $("qR").setAttribute("aria-label", b + " picture");
    for (const s of ["L", "R"]) {
      const bt = $("q" + s); bt.disabled = true; bt.className = "pick"; $("q" + s + "tag").textContent = ""; $("q" + s + "tag").className = "tag";
    }
    $("qVerdict").textContent = ""; $("qVerdict").className = "verdict";
    $("qNext").hidden = true;
    $("qAsk").textContent = "Get ready. A " + LABEL[r.mat] + " pair is coming, " + (together ? "both pictures for " : "each picture for ") + seconds(dur) + ".";
    let t = 0;
    for (const n of [3, 2, 1]) { const k = t; later(k, () => { $("qCount").textContent = n; }); t += STEP; }
    later(t, () => { $("qCount").textContent = ""; $("qAsk").textContent = "Look."; $("qL").classList.add("lit"); if (together) $("qR").classList.add("lit"); });
    let end = t + dur;
    if (together) later(end, () => { $("qL").classList.remove("lit"); $("qR").classList.remove("lit"); });
    else {
      later(end, () => $("qL").classList.remove("lit"));
      later(end + GAP, () => $("qR").classList.add("lit"));
      end += GAP + dur;
      later(end, () => $("qR").classList.remove("lit"));
    }
    later(end, () => {
      phase = "ask";
      $("qAsk").textContent = "Which one was the real photo, the " + a + " or the " + b + "? (" + LABEL[r.mat] + ")";
      $("qL").disabled = $("qR").disabled = false; $("qL").focus({ preventScroll: true });
    });
  }

  function answer(side) {          // side is "L" or "R"
    if (answered || phase !== "ask") return;
    answered = true; phase = "done";
    const r = rounds[at], photoSide = r.photoLeft ? "L" : "R", ok = side === photoSide;
    r.picked = side; r.ok = ok; if (ok) score++;
    for (const s of ["L", "R"]) {
      const b = $("q" + s), isPhoto = s === photoSide;
      b.disabled = true; b.classList.add("shown");
      if (isPhoto) b.classList.add("right"); else if (s === side) b.classList.add("wrong");
      const t = $("q" + s + "tag"); t.textContent = isPhoto ? "photo" : "generated"; t.className = "tag " + (isPhoto ? "photo" : "gen");
    }
    $("qAsk").textContent = rounds[at].dur >= TOGETHER_FROM ? "The pair, as you saw it." : "The pair, in the order you saw them.";
    $("qVerdict").textContent = ok ? "Correct." : "Not quite. You picked the generated one.";
    $("qVerdict").className = "verdict " + (ok ? "ok" : "no");
    $("qTally").textContent = score + " of " + (at + 1);
    $("qNext").textContent = at + 1 < ROUNDS ? "Next round" : "See your score";
    $("qNext").hidden = false; $("qNext").focus();
  }

  function next() {
    if (!answered) return;
    at++;
    if (at < ROUNDS) showRound(); else showEnd();
  }

  function showEnd() {
    $("qRound").hidden = true; $("qEnd").hidden = false;
    const pct = Math.round(score / ROUNDS * 100);
    $("qScore").textContent = score + " of " + ROUNDS + " correct (" + pct + "%)";
    $("qSetting").textContent = "Pictures shown for " + seconds(rounds[0].dur) + (rounds[0].dur >= TOGETHER_FROM ? ", both together." : " each, one after the other.");
    $("qMeaning").textContent =
      score >= 6 ? "You can tell them apart. Look at the ones you got wrong, and at what gave the generated ones away." :
      score === 5 ? "A little better than guessing, which gives 3 or 4 of 7, but that can happen by luck." :
      score >= 2 ? "That is about what guessing gives, which is 3 or 4 of 7. On these pictures the two were hard to tell apart." :
      "Fewer than chance would give. The generated pictures looked more like photos to you than the photos did.";
    const box = $("qReview"); box.textContent = "";
    rounds.forEach((r, i) => {
      const f = document.createElement("figure"); f.className = r.ok ? "right" : "wrong";
      const two = document.createElement("div"); two.className = "two";
      for (const photo of r.photoLeft ? [true, false] : [false, true]) {
        const s = document.createElement("span"), im = document.createElement("img"), b = document.createElement("b");
        im.src = photo ? r.photo : r.gen; im.alt = photo ? "photo of " + LABEL[r.mat] : "generated " + LABEL[r.mat];
        b.textContent = photo ? "photo" : "generated"; b.className = photo ? "photo" : "gen";
        s.append(im, b); two.append(s);
      }
      const cap = document.createElement("figcaption"), a = document.createElement("span"), c = document.createElement("span");
      a.textContent = (i + 1) + ". " + LABEL[r.mat]; c.textContent = r.ok ? "right" : "wrong";
      cap.append(a, c); f.append(two, cap); box.append(f);
    });
    $("qScoreH").scrollIntoView({ block: "start" });
    $("qAgain").focus({ preventScroll: true });
  }

  async function init() {
    $("qL").addEventListener("click", () => answer("L"));
    $("qR").addEventListener("click", () => answer("R"));
    $("qNext").addEventListener("click", next);
    $("qGo").addEventListener("click", () => { $("qStart").hidden = true; $("qRound").hidden = false; showRound(); });
    $("qAgain").addEventListener("click", async () => {
      $("qEnd").hidden = true; $("qStart").hidden = false; await prepare();
    });
    addEventListener("keydown", (e) => {
      if (e.metaKey || e.ctrlKey || e.altKey || $("qRound").hidden) return;
      if (e.key === "ArrowLeft") { e.preventDefault(); answer("L"); }
      else if (e.key === "ArrowRight") { e.preventDefault(); answer("R"); }
      else if (e.key === "Enter" && answered && document.activeElement !== $("qNext")) { e.preventDefault(); next(); }
    });
    try {
      const [m, ...imgs] = await Promise.all([UniversalModel.load("assets/model/"), ...Object.keys(FILES).map((n) => loadImage("assets/quiz/" + FILES[n] + ".jpg"))]);
      model = m; Object.keys(FILES).forEach((n, i) => { photos[n] = imgs[i]; });
    } catch (e) {
      $("qStartMsg").textContent = "This page needs a browser with WebGL2, because the network runs on your graphics card. " + e.message;
      return;
    }
    await prepare();
  }
  init();
})();
