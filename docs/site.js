/* Shared by index.html and report.html: link cards, video embed, before/after gallery, optional test results. */
(() => {
  "use strict";
  const cfg = window.SITE || {};
  const $ = (id) => document.getElementById(id);

  // links from config.js; an empty value greys the link out
  document.querySelectorAll("[data-link]").forEach((el) => {
    const url = cfg[el.dataset.link];
    if (url) { el.href = url; if (/^https?:/.test(url)) el.target = "_blank", el.rel = "noopener"; }
    else { el.removeAttribute("href"); el.classList.add("off"); }
  });

  // video
  const vb = $("videobox");
  if (vb && cfg.videoUrl) {
    let v = cfg.videoUrl; const ym = v.match(/(?:youtu\.be\/|youtube\.com\/(?:watch\?(?:.*&)?v=|embed\/|shorts\/))([\w-]{11})/); if (ym) v = "https://www.youtube.com/embed/" + ym[1];
    const st = "width:100%;max-width:960px;border:2px solid #20262B;border-radius:10px";
    vb.innerHTML = /\.(mp4|webm)$/i.test(v)
      ? '<video controls preload="metadata" style="' + st + '" src="' + v + '"></video>'
      : '<iframe style="' + st + ';aspect-ratio:16/9" src="' + v + '" title="Project video" allowfullscreen></iframe>';
  }

  // optional test-set numbers: drop test_metrics.json into the site folder as results.json
  fetch("results.json").then((r) => (r.ok ? r.json() : null)).then((m) => {
    if (!m || m.map50 === undefined) return;
    window.__testMetrics = m;
    const row = $("testrow");
    if (row) { $("t50").textContent = m.map50.toFixed(3); $("t5095").textContent = m.map5095.toFixed(3); row.hidden = false; }
    document.querySelectorAll("[data-test]").forEach((el) => {
      const k = el.dataset.test; el.textContent = (k === "n" ? "" : m[k].toFixed(3)); el.closest("[hidden]")?.removeAttribute("hidden");
    });
    document.dispatchEvent(new Event("testmetrics"));
  }).catch(() => {});

  // before / after gallery
  const gal = $("gal");
  if (gal) {
    fetch("gallery/manifest.json").then((r) => (r.ok ? r.json() : [])).then((items) => {
      if (!items.length) return;
      const limit = +(gal.dataset.limit || items.length);
      items.slice(0, limit).forEach((it, i) => { const c = card(it, i); c.classList.add("rv"); c.style.setProperty("--d", (i % 2) * 0.1 + "s"); gal.appendChild(c); });
      if (window.__observeSite) window.__observeSite();
      ["examples", "examples-lane", "nav-examples"].forEach((id) => $(id) && ($(id).hidden = false));
    }).catch(() => {});
  }
  function card(it, i) {
    const d = document.createElement("div"); d.className = "gcard";
    const found = Object.entries(it.found).map(([k, v]) => v + " × " + k).join(", ") || "nothing detected";
    d.innerHTML =
      '<div class="cmp"><img class="bot" alt="Original photo ' + (i + 1) + '" src="' + it.before + '">' +
      '<img class="top" alt="Model prediction for photo ' + (i + 1) + '" src="' + it.after + '" style="clip-path:inset(0 0 0 50%)">' +
      '<span class="tag l">Original</span><span class="tag r">Model prediction</span>' +
      '<input type="range" min="0" max="100" value="50" aria-label="Compare original and prediction"><div class="bar2" style="left:50%"></div></div>' +
      '<div class="gfoot"><span><span class="badge ' + (it.violation ? "bad" : "ok") + '">' + (it.violation ? "Violation" : "No violation") + '</span> ' + found + '</span>' +
      (it.truth ? '<button class="btn alt" type="button">Show ground truth</button>' : "") + "</div>";
    const top = d.querySelector(".top"), bar = d.querySelector(".bar2"), bot = d.querySelector(".bot"), tag = d.querySelector(".tag.l");
    const cmp = d.querySelector(".cmp"), inp = d.querySelector("input");
    inp.addEventListener("pointerdown", () => cmp.classList.add("drag"));
    inp.addEventListener("keydown", () => cmp.classList.add("drag"));
    addEventListener("pointerup", () => cmp.classList.remove("drag"));
    d.dataset.sweep = "1";
    d.querySelector("input").oninput = (e) => { top.style.clipPath = "inset(0 0 0 " + e.target.value + "%)"; bar.style.left = e.target.value + "%"; };
    const btn = d.querySelector("button");
    if (btn) { let t = false; btn.onclick = () => { t = !t; bot.src = t ? it.truth : it.before; tag.textContent = t ? "Ground truth" : "Original"; btn.textContent = t ? "Show original" : "Show ground truth"; }; }
    return d;
  }

  // ---------- motion + navigation (progressive enhancement; the page works without it)
  const calm = window.matchMedia && matchMedia("(prefers-reduced-motion: reduce)").matches;
  const bar = $("bar"), nav = $("nav"), menu = $("menu");
  if (bar) {
    const onScroll = () => {
      const h = document.documentElement.scrollHeight - innerHeight;
      bar.style.setProperty("--p", h > 0 ? Math.min(1, scrollY / h).toFixed(3) : 0);
      bar.classList.toggle("stuck", scrollY > 8);
    };
    addEventListener("scroll", onScroll, { passive: true }); onScroll();
  }
  if (menu && nav) {
    const set = (o) => { nav.classList.toggle("open", o); menu.setAttribute("aria-expanded", o); };
    menu.onclick = () => set(!nav.classList.contains("open"));
    nav.addEventListener("click", (e) => { if (e.target.closest("a")) set(false); });
    addEventListener("keydown", (e) => { if (e.key === "Escape") set(false); });
  }
  // active nav link follows the section in view
  if (nav && "IntersectionObserver" in window) {
    const links = [...nav.querySelectorAll('a[href^="#"]')].filter((a) => a.getAttribute("href").length > 1 && !a.classList.contains("cta"));
    const map = new Map(links.map((a) => [a.getAttribute("href").slice(1), a]));
    const spy = new IntersectionObserver((es) => es.forEach((e) => {
      const a = map.get(e.target.id);
      if (a && e.isIntersecting) { links.forEach((l) => l.classList.remove("on")); a.classList.add("on"); }
    }), { rootMargin: "-45% 0px -50% 0px" });
    map.forEach((_, id) => { const el = $(id); if (el) spy.observe(el); });
  }
  // count-up numbers
  const fmt = (el, v) => { const d = +(el.dataset.dec || 0); el.textContent = v.toFixed(d) + (el.dataset.suf || ""); };
  function countUp(el) {
    const to = +el.dataset.count;
    if (calm) return fmt(el, to);
    const t0 = performance.now(), dur = 1100;
    (function tick(t) { const k = Math.min(1, (t - t0) / dur); fmt(el, to * (1 - Math.pow(1 - k, 3))); if (k < 1) requestAnimationFrame(tick); })(t0);
  }
  // reveal on scroll: each thing animates once
  function observe() {
    if (!("IntersectionObserver" in window)) { document.querySelectorAll(".rv,.flow,.bars").forEach((e) => e.classList.add("in")); return; }
    const io = new IntersectionObserver((es) => es.forEach((e) => {
      if (!e.isIntersecting) return;
      const el = e.target; el.classList.add("in"); io.unobserve(el);
      el.querySelectorAll("[data-count]").forEach(countUp);
      if (el.dataset.sweep) { const cmp = el.querySelector(".cmp"), inp = el.querySelector("input"); if (!calm && cmp) { inp.value = 85; inp.dispatchEvent(new Event("input")); setTimeout(() => { inp.value = 50; inp.dispatchEvent(new Event("input")); }, 700); } }
    }), { threshold: 0.2 });
    document.querySelectorAll(".rv:not(.seen),.flow:not(.seen),.bars:not(.seen),.stats:not(.seen)").forEach((e) => { e.classList.add("seen"); io.observe(e); });
  }
  window.__observeSite = observe;
  // zero the stat numbers only when we are able to animate them in
  document.querySelectorAll(".stats [data-count]").forEach((el) => { if (!calm && "IntersectionObserver" in window) fmt(el, 0); });
  observe();
})();
