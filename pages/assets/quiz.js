/* Photo or generated? Each round pairs a random piece of a photo with a piece made by the network
 * at a random place, on this computer. Both go through the same JPEG step so compression is no clue. */
(function () {
  "use strict";
  const $ = (id) => document.getElementById(id);
  const ROUNDS = 10, SIZE = 256, JPEG = 0.92;
  const FILES = { soil: "soil", pine: "pine", dark_rock: "dark_rock", marble: "marble", osb: "osb", desert_sand: "desert_sand", carved_layer_stack: "carved_layer_stack" };
  const LABEL = { soil: "soil", pine: "pine", dark_rock: "dark rock", marble: "marble", osb: "wood board", desert_sand: "sand", carved_layer_stack: "carved stone" };

  let model = null, photos = {}, rounds = [], at = 0, score = 0, answered = false;

  const rand = (n) => Math.floor(Math.random() * n);
  function shuffle(a) { for (let i = a.length - 1; i > 0; i--) { const j = rand(i + 1); [a[i], a[j]] = [a[j], a[i]]; } return a; }
  const wait = () => new Promise((r) => setTimeout(r, 0));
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

  /* ten materials: every one at least once, the rest chosen at random */
  function pickMaterials() {
    const names = Object.keys(FILES), list = shuffle(names.slice());
    while (list.length < ROUNDS) list.push(names[rand(names.length)]);
    return shuffle(list).slice(0, ROUNDS);
  }

  async function prepare() {
    $("qStartMsg").textContent = "Making ten pictures on your computer…";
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

  function showRound() {
    const r = rounds[at]; answered = false;
    $("qTitle").textContent = "Round " + (at + 1) + " of " + ROUNDS;
    $("qTally").textContent = at ? score + " of " + at + " so far" : "";
    $("qMat").textContent = LABEL[r.mat];
    $("qLimg").src = r.photoLeft ? r.photo : r.gen;
    $("qRimg").src = r.photoLeft ? r.gen : r.photo;
    for (const s of ["L", "R"]) {
      const b = $("q" + s); b.disabled = false; b.className = "pick"; $("q" + s + "tag").textContent = ""; $("q" + s + "tag").className = "tag";
    }
    $("qVerdict").textContent = ""; $("qVerdict").className = "verdict";
    $("qNext").hidden = true;
  }

  function answer(side) {          // side is "L" or "R"
    if (answered) return;
    answered = true;
    const r = rounds[at], photoSide = r.photoLeft ? "L" : "R", ok = side === photoSide;
    r.picked = side; r.ok = ok; if (ok) score++;
    for (const s of ["L", "R"]) {
      const b = $("q" + s), isPhoto = s === photoSide;
      b.disabled = true; b.classList.add("shown");
      if (isPhoto) b.classList.add("right"); else if (s === side) b.classList.add("wrong");
      const t = $("q" + s + "tag"); t.textContent = isPhoto ? "photo" : "generated"; t.className = "tag " + (isPhoto ? "photo" : "gen");
    }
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
    $("qMeaning").textContent =
      score >= 9 ? "You can tell them apart. Look at the ones you got wrong, and at what gave the generated ones away." :
      score >= 7 ? "Better than guessing, which would give about 5 of 10, but the network fooled you some of the time." :
      score >= 4 ? "That is about what guessing gives, which is 5 of 10. On these pictures the two were hard to tell apart." :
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
