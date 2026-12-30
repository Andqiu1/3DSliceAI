(function () {
  "use strict";
  const stage = document.getElementById("stage");
  const slides = Array.from(stage.querySelectorAll(".slide"));
  const bar = document.querySelector("#bar i");
  const count = document.getElementById("count");
  const hud = document.getElementById("hud");
  const notes = document.getElementById("notes");
  const pad = (n) => String(n).padStart(2, "0");
  let i = 0;

  // footer with the running slide number on every slide except the covers
  slides.forEach((s, k) => {
    if (s.classList.contains("cover")) return;
    const f = document.createElement("div");
    f.className = "foot";
    f.innerHTML = "<span>Infinite texture synthesis</span><span>" + pad(k + 1) + " / " + pad(slides.length) + "</span>";
    s.appendChild(f);
  });

  function fit() {
    const s = Math.min(innerWidth / 1280, innerHeight / 720);
    stage.style.transform = "scale(" + s + ")";
  }
  function show(n, push) {
    i = Math.max(0, Math.min(slides.length - 1, n));
    slides.forEach((s, k) => s.classList.toggle("on", k === i));
    bar.style.width = ((i + 1) / slides.length * 100) + "%";
    count.textContent = (i + 1) + " / " + slides.length;
    if (push !== false) history.replaceState(null, "", "#" + (i + 1));
    document.title = (slides[i].dataset.title || "Slides") + ": Infinite Texture Synthesis";
    const a = slides[i].querySelector(".notes");
    notes.innerHTML = "<b>Speaker notes</b>" + (a ? a.innerHTML : "No notes for this slide.");
  }
  const next = () => show(i + 1), prev = () => show(i - 1);

  addEventListener("keydown", (e) => {
    if (e.metaKey || e.ctrlKey || e.altKey) return;
    if ((e.key === "Enter" || e.key === " ") && e.target.closest("button, a")) return;   // they press what has the focus
    switch (e.key) {
      case "ArrowRight": case "ArrowDown": case "PageDown": case " ": case "Enter": e.preventDefault(); next(); break;
      case "ArrowLeft": case "ArrowUp": case "PageUp": case "Backspace": e.preventDefault(); prev(); break;
      case "Home": show(0); break;
      case "End": show(slides.length - 1); break;
      case "f": case "F": toggleFs(); break;
      case "n": case "N": notes.classList.toggle("on"); break;
    }
  });
  function toggleFs() {
    if (!document.fullscreenElement) document.documentElement.requestFullscreen && document.documentElement.requestFullscreen();
    else document.exitFullscreen();
  }
  document.getElementById("prev").addEventListener("click", (e) => { prev(); if (e.detail) e.target.blur(); });   // a click leaves no frame around the strip
  document.getElementById("next").addEventListener("click", (e) => { next(); if (e.detail) e.target.blur(); });
  document.getElementById("fs").addEventListener("click", toggleFs);
  document.getElementById("nt").addEventListener("click", () => notes.classList.toggle("on"));
  document.getElementById("pdf").addEventListener("click", () => print());
  hud.querySelectorAll("button").forEach((b) => b.addEventListener("click", (e) => { if (e.detail) b.blur(); }));   // so that Space and Enter turn the page again

  let tx = null;
  addEventListener("touchstart", (e) => { tx = e.touches[0].clientX; }, { passive: true });
  addEventListener("touchend", (e) => {
    if (tx === null) return; const dx = e.changedTouches[0].clientX - tx; tx = null;
    if (Math.abs(dx) > 40) dx < 0 ? next() : prev();
  });
  let hideT; const wake = () => { hud.classList.remove("hide"); clearTimeout(hideT); hideT = setTimeout(() => hud.classList.add("hide"), 2500); };
  addEventListener("mousemove", wake); wake();
  addEventListener("resize", fit);
  addEventListener("hashchange", () => show((parseInt(location.hash.slice(1), 10) || 1) - 1, false));

  fit();
  show((parseInt(location.hash.slice(1), 10) || 1) - 1, false);
})();
