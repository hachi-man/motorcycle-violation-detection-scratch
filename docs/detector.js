/* In-browser inference for the from-scratch detector. Mirrors detector/predict.py:
   letterbox (cv2-style bilinear) -> network -> heatmap peaks -> class-agnostic NMS -> boxes. */
(() => {
  "use strict";
  const NAMES = ["helmet", "motorcycle_normal", "motorcycle_overloaded", "no_helmet"];
  const VIOLATIONS = new Set(["no_helmet", "motorcycle_overloaded"]);
  const S = 512, STRIDE = 4, K = 100, NMS_IOU = 0.5;
  const $ = (id) => document.getElementById(id);
  const cfg = window.SITE || {};

  let session = null, current = null; // current = {img, raw:{heat,wh,off}, lb:{r,left,top}}

  // ---------- setup: download model and runtime in parallel, show progress, accept a photo while loading
  let pending = null;
  const base = new URL(".", document.baseURI).href;
  // the loader is a .js file (not .mjs) so any server, including Windows ones, sends a JavaScript content type
  ort.env.wasm.wasmPaths = { mjs: base + "vendor/ort-wasm-simd-threaded.loader.js", wasm: base + "vendor/ort-wasm-simd-threaded.wasm" };
  ort.env.wasm.numThreads = self.crossOriginIsolated ? Math.min(4, navigator.hardwareConcurrency || 2) : 1;
  const t0 = performance.now();
  const MODEL_BYTES = 11045943;
  const mb = (n) => (n / 1048576).toFixed(1) + " MB";

  async function fetchModel() {
    if (window.MODEL_B64) return Uint8Array.from(atob(window.MODEL_B64), (c) => c.charCodeAt(0));
    const res = await fetch(base + "model/detector.onnx");
    if (!res.ok) throw new Error("model file not found (HTTP " + res.status + ")");
    const reader = res.body.getReader(), chunks = [];
    let got = 0;
    for (;;) {
      const { done, value } = await reader.read();
      if (done) break;
      chunks.push(value); got += value.length;
      $("meta").textContent = "Loading the model… " + mb(got) + " of " + mb(MODEL_BYTES);
      if ($("loadbar")) $("loadbar").style.transform = "scaleX(" + Math.min(0.92, got / MODEL_BYTES * 0.92) + ")";
    }
    const out = new Uint8Array(got); let p = 0;
    for (const c of chunks) { out.set(c, p); p += c.length; }
    return out;
  }
  // fetch the runtime at the same time so it is already cached when ONNX Runtime asks for it
  const warmRuntime = fetch(ort.env.wasm.wasmPaths.wasm).then((r) => r.arrayBuffer()).catch(() => {});

  $("meta").textContent = "Loading the model…";
  Promise.all([fetchModel(), warmRuntime])
    .then(([bytes]) => { $("meta").textContent = "Starting the model…"; if ($("loadbar")) $("loadbar").style.transform = "scaleX(.97)"; return ort.InferenceSession.create(bytes, { executionProviders: ["wasm"], graphOptimizationLevel: "all" }); })
    .then((s) => {
      session = s;
      if ($("load")) { $("loadbar").style.transform = "scaleX(1)"; setTimeout(() => $("load").classList.add("done"), 350); }
      $("meta").textContent = "Model ready (" + ((performance.now() - t0) / 1000).toFixed(1) + " s to load).";
      if (pending) { const p = pending; pending = null; run(p); }
    })
    .catch((e) => { $("meta").innerHTML = '<span class="fail">The model could not be loaded: ' + e.message + ". Reload the page to try again.</span>"; $("busy").style.display = "none"; if ($("load")) $("load").classList.add("done"); });

  // examples (optional): examples/manifest.json = ["a.jpg","b.jpg"]
  fetch("examples/manifest.json").then((r) => (r.ok ? r.json() : [])).then((list) => {
    if (!list.length) return;
    const box = $("samples");
    box.style.display = "flex";
    list.forEach((f) => {
      const im = new Image(); im.src = "examples/" + f; im.alt = "Example " + f; im.tabIndex = 0;
      const go = () => loadSrc(im.src);
      im.onclick = go; im.onkeydown = (e) => { if (e.key === "Enter") go(); };
      box.appendChild(im);
    });
  }).catch(() => {});

  // ---------- input
  const drop = $("drop"), file = $("file");
  drop.onclick = () => file.click();
  drop.onkeydown = (e) => { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); file.click(); } };
  $("another").onclick = () => file.click();
  file.onchange = () => file.files[0] && loadFile(file.files[0]);
  ["dragenter", "dragover"].forEach((t) => document.addEventListener(t, (e) => { e.preventDefault(); drop.classList.add("over"); }));
  ["dragleave", "drop"].forEach((t) => document.addEventListener(t, (e) => { e.preventDefault(); drop.classList.remove("over"); }));
  document.addEventListener("drop", (e) => { const f = e.dataTransfer.files[0]; if (f) loadFile(f); });
  document.addEventListener("paste", (e) => {
    const it = [...(e.clipboardData?.items || [])].find((i) => i.type.startsWith("image/"));
    if (it) loadFile(it.getAsFile());
  });
  $("conf").oninput = () => { $("confv").textContent = (conf()).toFixed(2); if (current) render(); };
  $("save").onclick = () => {
    const a = document.createElement("a");
    a.download = "detection.png"; a.href = $("out").toDataURL("image/png"); a.click();
  };
  const conf = () => +$("conf").value / 100;

  function loadFile(f) {
    if (!f.type.startsWith("image/")) return fail("That file is not an image. Choose a JPG, PNG or WebP photo.");
    const url = URL.createObjectURL(f);
    loadSrc(url, () => URL.revokeObjectURL(url));
  }
  function loadSrc(src, done) {
    const img = new Image();
    img.onload = () => { done && done(); run(img); };
    img.onerror = () => fail("This image could not be opened. Try a different file.");
    img.src = src;
  }
  function fail(msg) { $("verdict").textContent = "Could not read the photo"; $("hint").innerHTML = '<span class="fail">' + msg + "</span>"; }

  // ---------- pipeline
  async function run(img) {
    drop.style.display = "none"; $("view").style.display = "block";
    if (!session) { // model still downloading: show the photo and analyse it automatically when ready
      pending = img;
      const cv = $("out"); cv.width = img.naturalWidth; cv.height = img.naturalHeight; cv.getContext("2d").drawImage(img, 0, 0);
      $("busy").textContent = "Loading the model… your photo will be analysed automatically"; $("busy").style.display = "flex";
      return;
    }
    $("busy").textContent = "Detecting…"; $("busy").style.display = "flex";
    await new Promise((r) => setTimeout(r, 30)); // let the spinner paint
    try {
      const t = performance.now();
      const { tensor, r, left, top } = preprocess(img);
      const o = await session.run({ images: tensor });
      const ms = Math.round(performance.now() - t);
      current = { img, raw: { heat: o.heat.data, wh: o.wh.data, off: o.off.data }, lb: { r, left, top } };
      $("meta").textContent = "Analysed in " + ms + " ms, on this device.";
      $("save").disabled = false;
      render(true);
    } catch (e) {
      fail("Detection failed: " + e.message);
    } finally { $("busy").style.display = "none"; }
  }

  // cv2.INTER_LINEAR-compatible bilinear resize straight into the padded 512x512 CHW tensor
  function preprocess(img) {
    const w = img.naturalWidth, h = img.naturalHeight;
    const c = document.createElement("canvas"); c.width = w; c.height = h;
    const cx = c.getContext("2d", { willReadFrequently: true });
    cx.drawImage(img, 0, 0);
    const src = cx.getImageData(0, 0, w, h).data;
    const r = S / Math.max(h, w);
    const nh = Math.max(1, Math.round(h * r)), nw = Math.max(1, Math.round(w * r));
    const top = Math.floor((S - nh) / 2), left = Math.floor((S - nw) / 2);
    const plane = S * S, data = new Float32Array(3 * plane).fill(114 / 255);
    const sx = w / nw, sy = h / nh;
    for (let y = 0; y < nh; y++) {
      let fy = (y + 0.5) * sy - 0.5, y0 = Math.floor(fy); const wy = fy - y0;
      const ya = Math.min(Math.max(y0, 0), h - 1), yb = Math.min(Math.max(y0 + 1, 0), h - 1);
      for (let x = 0; x < nw; x++) {
        let fx = (x + 0.5) * sx - 0.5, x0 = Math.floor(fx); const wx = fx - x0;
        const xa = Math.min(Math.max(x0, 0), w - 1), xb = Math.min(Math.max(x0 + 1, 0), w - 1);
        const i00 = (ya * w + xa) * 4, i01 = (ya * w + xb) * 4, i10 = (yb * w + xa) * 4, i11 = (yb * w + xb) * 4;
        const o = (y + top) * S + (x + left);
        for (let ch = 0; ch < 3; ch++) {
          const v = (src[i00 + ch] * (1 - wx) + src[i01 + ch] * wx) * (1 - wy) + (src[i10 + ch] * (1 - wx) + src[i11 + ch] * wx) * wy;
          data[ch * plane + o] = Math.round(v) / 255;
        }
      }
    }
    return { tensor: new ort.Tensor("float32", data, [1, 3, S, S]), r, left, top };
  }

  function decode(raw, thr, lb, W, H) {
    const { heat, wh, off } = raw, Hh = S / STRIDE, hw = Hh * Hh, cand = [];
    for (let i = 0; i < heat.length; i++) if (heat[i] > thr) cand.push(i);
    cand.sort((a, b) => heat[b] - heat[a]);
    const top = cand.slice(0, K);
    let det = top.map((i) => {
      const c = Math.floor(i / hw), pix = i % hw, y = Math.floor(pix / Hh), x = pix % Hh;
      const cx = (x + off[pix]) * STRIDE, cy = (y + off[hw + pix]) * STRIDE;
      const w = Math.max(0, wh[pix]) * STRIDE, h = Math.max(0, wh[hw + pix]) * STRIDE;
      return { b: [cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2], s: heat[i], c };
    });
    // class-agnostic NMS
    const keep = [];
    for (const d of det) if (keep.every((k) => iou(k.b, d.b) <= NMS_IOU)) keep.push(d);
    return keep.map((d) => {
      const clip = (v, m) => Math.min(Math.max(v, 0), m);
      return { s: d.s, c: d.c, b: [clip((d.b[0] - lb.left) / lb.r, W), clip((d.b[1] - lb.top) / lb.r, H), clip((d.b[2] - lb.left) / lb.r, W), clip((d.b[3] - lb.top) / lb.r, H)] };
    });
  }
  function iou(a, b) {
    const iw = Math.max(0, Math.min(a[2], b[2]) - Math.max(a[0], b[0])), ih = Math.max(0, Math.min(a[3], b[3]) - Math.max(a[1], b[1]));
    const inter = iw * ih, ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter;
    return inter / (ua + 1e-9);
  }

  window.__dbg = { decode, state: () => current };

  // ---------- drawing + verdict
  let animTok = 0;
  function render(animate) {
    const { img, raw, lb } = current, W = img.naturalWidth, H = img.naturalHeight;
    const dets = decode(raw, conf(), lb, W, H);
    window.__lastDetections = dets; // used by automated tests
    const cv = $("out"); cv.width = W; cv.height = H;
    const g = cv.getContext("2d"); g.drawImage(img, 0, 0);
    const th = Math.max(2, Math.round(Math.min(W, H) / 250)), fs = Math.max(13, Math.round(Math.min(W, H) / 38));
    g.lineWidth = th; g.font = "600 " + fs + "px Barlow, Arial, sans-serif"; g.textBaseline = "top";
    const drawBox = (d) => {
      const name = NAMES[d.c], col = VIOLATIONS.has(name) ? "#D8322C" : "#1E8E5A";
      const [x1, y1, x2, y2] = d.b; g.strokeStyle = col; g.strokeRect(x1, y1, x2 - x1, y2 - y1);
      const label = name + " " + d.s.toFixed(2), tw = g.measureText(label).width + 8, th2 = fs + 6;
      const ly = y1 - th2 < 0 ? y1 : y1 - th2;
      g.fillStyle = col; g.fillRect(x1 - th / 2, ly, tw, th2);
      g.fillStyle = "#fff"; g.fillText(label, x1 + 3, ly + 3);
    };
    const tok = ++animTok;
    const calm = window.matchMedia && matchMedia("(prefers-reduced-motion: reduce)").matches;
    if (animate && !calm && dets.length) { // boxes appear one after another, once per photo
      const step = Math.min(110, 900 / dets.length);
      dets.forEach((d, i) => setTimeout(() => { if (tok === animTok) drawBox(d); }, 120 + i * step));
    } else dets.forEach(drawBox);
    const counts = Object.fromEntries(NAMES.map((n) => [n, 0]));
    dets.forEach((d) => counts[NAMES[d.c]]++);
    const bad = dets.some((d) => VIOLATIONS.has(NAMES[d.c]));
    const sign = $("sign");
    sign.className = "sign " + (dets.length ? (bad ? "bad" : "ok") : "");
    if (animate) { void sign.offsetWidth; sign.classList.add("pop"); }
    $("verdict").textContent = !dets.length ? "Nothing detected" : bad ? "Violation detected" : "No violation detected";
    $("counts").innerHTML = NAMES.filter((n) => counts[n]).map((n) =>
      '<li><span><span class="sw" style="background:' + (VIOLATIONS.has(n) ? "var(--red)" : "var(--green)") + '"></span>' + n + "</span><b>" + counts[n] + "</b></li>").join("");
    $("hint").textContent = dets.length ? "Move the confidence slider to show more or fewer detections." : "Try lowering the confidence slider, or use a photo where the motorcycles and riders are clearly visible.";
  }
})();
