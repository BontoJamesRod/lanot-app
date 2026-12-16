/* Lanot grading assistant prototype.
 *
 * Runs the exported ONNX model in the browser (onnxruntime-web, WASM, no
 * server), checks photo quality, lets a licensed grader confirm or correct
 * the grade, and keeps every record on the phone (IndexedDB). Nothing is
 * uploaded anywhere.
 */
"use strict";

const UNSURE_BELOW = 0.6;      // top probability under this: say "not sure"
const CLOSE_MARGIN = 0.15;     // top two closer than this: say "not sure"

// PNS/BAFS 180:2016 grade names, for display and for the grader's choices.
const STANDARD = {
  EF: "Mid current", S2: "Streaky two", S3: "Streaky three", I: "Current",
  G: "Soft seconds", H: "Soft brown", JK: "Seconds", M1: "Medium brown",
  "S-EF": "Mid current, machine-stripped", "S-S2": "Streaky two, machine-stripped",
  "S-S3": "Streaky three, machine-stripped", "S-I": "Current, machine-stripped",
  "S-G": "Soft seconds, machine-stripped", "S-H": "Soft brown, machine-stripped",
  "S-JK": "Seconds, machine-stripped", "S-M1": "Medium brown, machine-stripped",
  Y1: "Residual, fine", Y2: "Residual, coarse", O: "String", T: "Tow (under 60 cm)", WS: "Wide strips",
};

const $ = (id) => document.getElementById(id);
const state = { session: null, meta: null, current: null };

/* ---------- storage (IndexedDB) ---------- */

const db = (() => {
  let handle;
  const open = () => handle ||= new Promise((resolve, reject) => {
    const req = indexedDB.open("lanot", 1);
    req.onupgradeneeded = () => req.result.createObjectStore("records", { keyPath: "id" });
    req.onsuccess = () => resolve(req.result);
    req.onerror = () => reject(req.error);
  });
  const tx = async (mode, fn) => {
    const d = await open();
    return new Promise((resolve, reject) => {
      const t = d.transaction("records", mode);
      const out = fn(t.objectStore("records"));
      t.oncomplete = () => resolve(out.result ?? out);
      t.onerror = () => reject(t.error);
    });
  };
  return {
    put: (r) => tx("readwrite", (s) => s.put(r)),
    all: () => tx("readonly", (s) => s.getAll()),
    get: (id) => tx("readonly", (s) => s.get(id)),
  };
})();

/* ---------- model ---------- */

async function loadModel() {
  try {
    state.meta = await (await fetch("model/meta.json")).json();
    ort.env.wasm.wasmPaths = new URL("vendor/", location.href).href; // a full URL: a bare "vendor/" is read as a module name
    ort.env.wasm.numThreads = 1; // threads need cross-origin isolation; one thread is fast enough here
    state.session = await ort.InferenceSession.create("model/lanot.onnx", { executionProviders: ["wasm"] });
    $("modelState").textContent = "Model ready, works offline";
    $("modelState").className = "model-state ok";
  } catch (err) {
    console.error(err);
    $("modelState").textContent = "No model: grader grades by hand";
    $("modelState").className = "model-state bad";
  }
}

/** Same preprocessing as evaluation in training: resize the short side, center crop, ImageNet normalize. */
function toTensor(img) {
  const { input_size: size, resize, mean, std } = state.meta;
  const scale = resize / Math.min(img.naturalWidth, img.naturalHeight);
  const w = Math.round(img.naturalWidth * scale), h = Math.round(img.naturalHeight * scale);
  const canvas = document.createElement("canvas");
  canvas.width = size; canvas.height = size;
  const ctx = canvas.getContext("2d");
  ctx.imageSmoothingQuality = "high";
  ctx.drawImage(img, (size - w) / 2, (size - h) / 2, w, h);
  const px = ctx.getImageData(0, 0, size, size).data;
  const area = size * size, data = new Float32Array(3 * area);
  for (let i = 0; i < area; i++) {
    for (let c = 0; c < 3; c++) data[c * area + i] = (px[i * 4 + c] / 255 - mean[c]) / std[c];
  }
  return new ort.Tensor("float32", data, [1, 3, size, size]);
}

/**
 * Tiled models (meta.tiles 5): resize the short side to meta.scale, then take the four corner
 * tiles and the center tile, as torchvision's FiveCrop does in training.
 */
function toTiles(img) {
  const { input_size: size, scale: target, mean, std } = state.meta;
  const s = target / Math.min(img.naturalWidth, img.naturalHeight);
  const w = Math.round(img.naturalWidth * s), h = Math.round(img.naturalHeight * s);
  const full = document.createElement("canvas");
  full.width = w; full.height = h;
  const fctx = full.getContext("2d");
  fctx.imageSmoothingQuality = "high";
  fctx.drawImage(img, 0, 0, w, h);
  const offsets = [[0, 0], [w - size, 0], [0, h - size], [w - size, h - size],
    [Math.round((w - size) / 2), Math.round((h - size) / 2)]];
  const area = size * size, data = new Float32Array(offsets.length * 3 * area);
  offsets.forEach(([x, y], t) => {
    const px = fctx.getImageData(x, y, size, size).data;
    for (let i = 0; i < area; i++) {
      for (let c = 0; c < 3; c++) data[(t * 3 + c) * area + i] = (px[i * 4 + c] / 255 - mean[c]) / std[c];
    }
  });
  return new ort.Tensor("float32", data, [offsets.length, 3, size, size]);
}

async function classify(img) {
  if (!state.session) return null;
  const tiled = (state.meta.tiles || 1) > 1;
  const out = await state.session.run({ image: tiled ? toTiles(img) : toTensor(img) });
  const all = Array.from(out.logits.data), k = state.meta.grades.length, n = all.length / k;
  // Average the logits over tiles (one row when not tiled), as in training.
  const logits = Array.from({ length: k }, (_, j) => {
    let s = 0;
    for (let t = 0; t < n; t++) s += all[t * k + j];
    return s / n;
  });
  const max = Math.max(...logits);
  const exp = logits.map((v) => Math.exp(v - max));
  const sum = exp.reduce((a, b) => a + b, 0);
  return state.meta.grades
    .map((g, i) => ({ grade: g, p: exp[i] / sum }))
    .sort((a, b) => b.p - a.p);
}

/* ---------- photo quality ---------- */

function qualityChecks(img) {
  const n = 256;
  const c = document.createElement("canvas");
  c.width = n; c.height = n;
  const ctx = c.getContext("2d");
  ctx.drawImage(img, 0, 0, n, n);
  const px = ctx.getImageData(0, 0, n, n).data;
  const gray = new Float32Array(n * n);
  let sum = 0;
  for (let i = 0; i < n * n; i++) { gray[i] = 0.299 * px[i * 4] + 0.587 * px[i * 4 + 1] + 0.114 * px[i * 4 + 2]; sum += gray[i]; }
  const mean = sum / (n * n);
  // Variance of the Laplacian: low means blurry.
  let lsum = 0, lsq = 0, k = 0;
  for (let y = 1; y < n - 1; y++) for (let x = 1; x < n - 1; x++) {
    const i = y * n + x;
    const l = 4 * gray[i] - gray[i - 1] - gray[i + 1] - gray[i - n] - gray[i + n];
    lsum += l; lsq += l * l; k++;
  }
  const lapVar = lsq / k - (lsum / k) ** 2;
  const short = Math.min(img.naturalWidth, img.naturalHeight);
  return [
    mean < 60 ? { ok: false, text: "Too dark: turn on the box light" } :
      mean > 225 ? { ok: false, text: "Too bright: glare on the fiber" } : { ok: true, text: "Light OK" },
    lapVar < 60 ? { ok: false, text: "Blurry: hold the phone still" } : { ok: true, text: "Sharp" },
    short < 480 ? { ok: false, text: "Low resolution" } : { ok: true, text: `${img.naturalWidth}×${img.naturalHeight}` },
  ];
}

/* ---------- screens ---------- */

function show(id) {
  document.querySelectorAll(".screen").forEach((s) => s.classList.toggle("active", s.id === id));
  $("back").hidden = id === "home";
  window.scrollTo(0, 0);
}

function loadImage(file) {
  return new Promise((resolve, reject) => {
    const img = new Image();
    img.onload = () => resolve(img);
    img.onerror = reject;
    img.src = URL.createObjectURL(file);
  });
}

function thumbnail(img, max = 480) {
  const s = Math.min(1, max / Math.max(img.naturalWidth, img.naturalHeight));
  const c = document.createElement("canvas");
  c.width = Math.round(img.naturalWidth * s); c.height = Math.round(img.naturalHeight * s);
  c.getContext("2d").drawImage(img, 0, 0, c.width, c.height);
  return c.toDataURL("image/jpeg", 0.8);
}

async function onPhoto(file) {
  if (!file) return;
  const img = await loadImage(file);
  $("photo").src = img.src;
  const checks = qualityChecks(img);
  $("checks").innerHTML = checks.map((c) => `<li class="${c.ok ? "" : "warn"}">${c.text}</li>`).join("");
  show("result");
  $("suggestion").innerHTML = `<p class="hint">Grading…</p>`;
  $("bars").innerHTML = "";

  const ranked = await classify(img);
  const photoOk = checks.every((c) => c.ok);
  state.current = { thumb: thumbnail(img), ranked, checks, photoOk };

  if (!ranked) {
    $("suggestion").innerHTML = `<div class="unsure">No model loaded on this phone. The grader grades by hand; the record is still saved.</div>`;
  } else {
    const [top, second] = ranked;
    const unsure = top.p < UNSURE_BELOW || top.p - second.p < CLOSE_MARGIN || !photoOk;
    $("suggestion").innerHTML = `
      <div class="suggest"><span class="grade">${top.grade}</span><span class="name">${STANDARD[top.grade] || ""}</span></div>
      ${unsure ? `<div class="unsure">Not sure${photoOk ? "" : " (photo check failed)"}. Between ${top.grade} and ${second.grade}: the grader decides.</div>` : ""}`;
    $("bars").innerHTML = ranked.map((r) => `
      <li><b>${r.grade}</b><span class="bar"><i style="width:${(r.p * 100).toFixed(1)}%"></i></span><span class="pct">${(r.p * 100).toFixed(0)}%</span></li>`).join("");
    state.current.unsure = unsure;
  }
  const sel = $("finalGrade");
  sel.innerHTML = `<option value="" disabled>Choose…</option>` +
    Object.entries(STANDARD).map(([g, name]) => `<option value="${g}">${g} (${name})</option>`).join("");
  sel.value = ranked && !state.current.unsure ? ranked[0].grade : "";
  const last = JSON.parse(localStorage.getItem("lanot.last") || "{}");
  for (const k of ["license", "establishment", "municipality", "lot"]) $(k).value = last[k] || "";
  $("weight").value = ""; $("notes").value = ""; $("lengthOk").checked = false;
}

function newId() {
  const b = crypto.getRandomValues(new Uint8Array(5));
  return "LN-" + Array.from(b, (x) => x.toString(16).padStart(2, "0")).join("").toUpperCase();
}

async function saveRecord(ev) {
  ev.preventDefault();
  const c = state.current;
  const f = (id) => $(id).value.trim();
  const rec = {
    id: newId(),
    created: new Date().toISOString(),
    grade: f("finalGrade"),
    license: f("license"),
    establishment: f("establishment"),
    municipality: f("municipality"),
    lot: f("lot"),
    weight_kg: f("weight") ? Number(f("weight")) : null,
    length_ok: $("lengthOk").checked,
    notes: f("notes"),
    ai_grade: c.ranked ? c.ranked[0].grade : null,
    ai_confidence: c.ranked ? Number(c.ranked[0].p.toFixed(3)) : null,
    ai_unsure: c.ranked ? !!c.unsure : null,
    photo_ok: c.photoOk,
    model: state.meta ? state.meta.model_id : null,
    thumb: c.thumb,
  };
  localStorage.setItem("lanot.last", JSON.stringify({ license: rec.license, establishment: rec.establishment, municipality: rec.municipality, lot: rec.lot }));
  await db.put(rec);
  renderRecord(rec);
  renderHome();
}

function qrSvg(rec) {
  // The QR carries the record's key fields, so it can be read with no internet.
  const payload = JSON.stringify({ id: rec.id, g: rec.grade, lic: rec.license, est: rec.establishment, mun: rec.municipality, lot: rec.lot, kg: rec.weight_kg, t: rec.created.slice(0, 10) });
  const qr = qrcode(0, "M");
  qr.addData(payload);
  qr.make();
  return qr.createSvgTag({ cellSize: 4, margin: 2, scalable: true });
}

const esc = (s) => String(s ?? "").replace(/[&<>"]/g, (ch) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[ch]));

function renderRecord(rec) {
  const agree = rec.ai_grade == null ? "" :
    rec.ai_grade === rec.grade ? `<span class="agree">Grader agreed with Lanot</span>` :
      `<span class="agree no">Grader changed ${esc(rec.ai_grade)} → ${esc(rec.grade)}</span>`;
  $("recordCard").innerHTML = `
    <div class="card-title">Quality record ${esc(rec.id)}</div>
    <div class="head"><span class="grade">${esc(rec.grade)}</span><div>${esc(STANDARD[rec.grade] || "")}<br>${agree}</div></div>
    <dl>
      <dt>Classifier license</dt><dd>${esc(rec.license)}</dd>
      <dt>Establishment</dt><dd>${esc(rec.establishment) || "—"}</dd>
      <dt>Municipality</dt><dd>${esc(rec.municipality) || "—"}</dd>
      <dt>Lot</dt><dd>${esc(rec.lot) || "—"}</dd>
      <dt>Weight</dt><dd>${rec.weight_kg != null ? esc(rec.weight_kg) + " kg" : "—"}</dd>
      <dt>Length ≥ 60 cm</dt><dd>${rec.length_ok ? "Yes" : "Not checked"}</dd>
      <dt>Date</dt><dd>${new Date(rec.created).toLocaleString()}</dd>
      ${rec.ai_grade ? `<dt>Lanot suggested</dt><dd>${esc(rec.ai_grade)} (${Math.round(rec.ai_confidence * 100)}%${rec.ai_unsure ? ", not sure" : ""})</dd>` : ""}
    </dl>
    <img src="${rec.thumb}" alt="" style="width:100%;border-radius:10px">
    <div class="qr">${qrSvg(rec)}</div>`;
  show("record");
}

async function renderHome() {
  const recs = (await db.all()).sort((a, b) => b.created.localeCompare(a.created));
  const withAi = recs.filter((r) => r.ai_grade);
  const agreed = withAi.filter((r) => r.ai_grade === r.grade).length;
  const kg = recs.reduce((s, r) => s + (r.weight_kg || 0), 0);
  $("stats").innerHTML = `
    <div class="stat"><b>${recs.length}</b><span>bundles recorded</span></div>
    <div class="stat"><b>${withAi.length ? Math.round((100 * agreed) / withAi.length) + "%" : "—"}</b><span>grader agreed with Lanot</span></div>
    <div class="stat"><b>${kg ? kg.toFixed(0) : "—"}</b><span>kg recorded</span></div>`;
  $("records").innerHTML = recs.length ? recs.map((r) => `
    <li data-id="${esc(r.id)}"><img src="${r.thumb}" alt=""><span class="g">${esc(r.grade)}</span>
    <span><div>${esc(r.establishment || r.municipality || r.id)}</div><div class="meta">${new Date(r.created).toLocaleDateString()}, ${esc(r.license)}${r.ai_grade && r.ai_grade !== r.grade ? " · corrected" : ""}</div></span></li>`).join("")
    : `<li class="empty"><b>No bundles graded yet</b><span>Take a photo of a bundle to make its first quality record.</span></li>`;
}

async function exportCsv() {
  const recs = await db.all();
  const cols = ["id", "created", "grade", "license", "establishment", "municipality", "lot", "weight_kg", "length_ok", "ai_grade", "ai_confidence", "ai_unsure", "photo_ok", "model", "notes"];
  const cell = (v) => { const s = String(v ?? ""); return /[",\n]/.test(s) ? `"${s.replace(/"/g, '""')}"` : s; };
  const csv = [cols.join(","), ...recs.map((r) => cols.map((c) => cell(r[c])).join(","))].join("\n");
  const a = document.createElement("a");
  a.href = URL.createObjectURL(new Blob([csv], { type: "text/csv" }));
  a.download = `lanot-records-${new Date().toISOString().slice(0, 10)}.csv`;
  a.click();
}

/* ---------- wire up ---------- */

$("camera").addEventListener("change", (e) => onPhoto(e.target.files[0]).finally(() => (e.target.value = "")));
$("gallery").addEventListener("change", (e) => onPhoto(e.target.files[0]).finally(() => (e.target.value = "")));
$("graderForm").addEventListener("submit", saveRecord);
$("back").addEventListener("click", () => show("home"));
$("newBundle").addEventListener("click", () => show("home"));
$("exportCsv").addEventListener("click", exportCsv);
$("records").addEventListener("click", async (e) => {
  const li = e.target.closest("li[data-id]");
  if (li) renderRecord(await db.get(li.dataset.id));
});

if ("serviceWorker" in navigator && window.isSecureContext) navigator.serviceWorker.register("sw.js");
renderHome();
loadModel();
