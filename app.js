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
const state = { session: null, meta: null, current: null, recordId: null, photoUrl: null, saving: false, installPrompt: null };

let toastTimer;
function toast(text) {
  const t = $("toast");
  t.textContent = text;
  t.hidden = false;
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => (t.hidden = true), 3500);
}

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
    del: (id) => tx("readwrite", (s) => s.delete(id)),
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
  let img;
  try {
    img = await loadImage(file);
  } catch {
    toast("That file isn't a photo this phone can open. Try a JPG or PNG.");
    return;
  }
  // Free the previous photo's memory; the record keeps its own small thumbnail.
  if (state.photoUrl) URL.revokeObjectURL(state.photoUrl);
  state.photoUrl = img.src;
  $("photo").src = img.src;
  const checks = qualityChecks(img);
  $("checks").innerHTML = checks.map((c) => `<li class="${c.ok ? "" : "warn"}">${c.text}</li>`).join("");
  $("retake").hidden = checks.every((c) => c.ok);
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
    if (unsure) $("retake").hidden = false; // a clearer photo often settles it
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
  if (state.saving || !state.current) return; // a double tap must not make two records
  state.saving = true;
  const btn = ev.target.querySelector("button[type=submit]");
  btn.disabled = true;
  try { await saveCurrent(); } finally { state.saving = false; btn.disabled = false; }
}

async function saveCurrent() {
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
  state.current = null;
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
    ${rec.thumb ? `<img class="record-photo" src="${esc(rec.thumb)}" alt="Bundle photo">` : ""}
    <div class="qr">${qrSvg(rec)}</div>`;
  state.recordId = rec.id;
  show("record");
}

function recordText(rec) {
  return [
    `Lanot quality record ${rec.id}`,
    `Grade: ${rec.grade}${STANDARD[rec.grade] ? ` (${STANDARD[rec.grade]})` : ""}`,
    `Classifier license: ${rec.license}`,
    rec.establishment && `Establishment: ${rec.establishment}`,
    rec.municipality && `Municipality: ${rec.municipality}`,
    rec.lot && `Lot: ${rec.lot}`,
    rec.weight_kg != null && `Weight: ${rec.weight_kg} kg`,
    `Date: ${new Date(rec.created).toLocaleString()}`,
  ].filter(Boolean).join("\n");
}

async function shareRecord() {
  const rec = await db.get(state.recordId);
  if (!rec) return;
  const text = recordText(rec);
  try {
    if (navigator.share) { await navigator.share({ title: `Lanot record ${rec.id}`, text }); return; }
    await navigator.clipboard.writeText(text);
    toast("Record copied. Paste it into a message.");
  } catch (err) {
    if (err && err.name !== "AbortError") toast("Couldn't share on this phone. Use Print or Export CSV instead.");
  }
}

async function deleteRecord() {
  const id = state.recordId;
  if (!id || !confirm(`Delete record ${id}? This can't be undone unless you have a backup.`)) return;
  await db.del(id);
  state.recordId = null;
  await renderHome();
  show("home");
  toast(`Record ${id} deleted.`);
}

// The order of grades in the standard, so the mix always reads the same way.
const ORDER = Object.keys(STANDARD);

function renderMix(recs) {
  $("mixPanel").hidden = recs.length === 0;
  if (!recs.length) return;
  const by = new Map();
  for (const r of recs) {
    const e = by.get(r.grade) || { n: 0, kg: 0 };
    e.n++; e.kg += r.weight_kg || 0;
    by.set(r.grade, e);
  }
  const rows = [...by].sort((a, b) => (ORDER.indexOf(a[0]) + 1 || 99) - (ORDER.indexOf(b[0]) + 1 || 99));
  const max = Math.max(...rows.map(([, e]) => e.n));
  $("mixTotal").textContent = `${recs.length} bundle${recs.length === 1 ? "" : "s"}`;
  $("mix").innerHTML = rows.map(([g, e]) => `
    <li><b>${esc(g)}</b><span class="bar"><i style="width:${((100 * e.n) / max).toFixed(1)}%"></i></span>
    <span class="pct">${e.n}${e.kg ? ` <small>(${e.kg.toFixed(0)} kg)</small>` : ""}</span></li>`).join("");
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
  renderMix(recs);
  $("search").hidden = recs.length < 4;
  const q = $("search").hidden ? "" : $("search").value.trim().toLowerCase();
  const shown = q ? recs.filter((r) => [r.id, r.grade, STANDARD[r.grade], r.lot, r.establishment, r.municipality, r.license, r.notes]
    .some((v) => String(v ?? "").toLowerCase().includes(q))) : recs;
  $("records").innerHTML = shown.length ? shown.map((r) => `
    <li data-id="${esc(r.id)}" tabindex="0" role="button" aria-label="Open record ${esc(r.id)}, grade ${esc(r.grade)}">${r.thumb ? `<img src="${esc(r.thumb)}" alt="">` : `<span class="noimg"></span>`}<span class="g">${esc(r.grade)}</span>
    <span><div>${esc(r.establishment || r.municipality || r.id)}</div><div class="meta">${new Date(r.created).toLocaleDateString()}, ${esc(r.license)}${r.lot ? `, lot ${esc(r.lot)}` : ""}${r.ai_grade && r.ai_grade !== r.grade ? ", corrected" : ""}</div></span></li>`).join("")
    : recs.length ? `<li class="empty"><b>No records match “${esc(q)}”</b><span>Try a grade, a lot number or a place.</span></li>`
    : `<li class="empty"><b>No bundles graded yet</b><span>Take a photo of a bundle to make its first quality record.</span></li>`;
}

function download(name, blob) {
  const a = document.createElement("a");
  a.href = URL.createObjectURL(blob);
  a.download = name;
  a.click();
  setTimeout(() => URL.revokeObjectURL(a.href), 10000);
}

const today = () => new Date().toISOString().slice(0, 10);

async function exportCsv() {
  const recs = await db.all();
  if (!recs.length) { toast("No records to export yet."); return; }
  const cols = ["id", "created", "grade", "license", "establishment", "municipality", "lot", "weight_kg", "length_ok", "ai_grade", "ai_confidence", "ai_unsure", "photo_ok", "model", "notes"];
  const cell = (v) => {
    let s = String(v ?? "");
    if (/^[=+\-@\t\r]/.test(s) && typeof v === "string") s = "'" + s; // stop Excel running typed text as a formula
    return /[",\n]/.test(s) ? `"${s.replace(/"/g, '""')}"` : s;
  };
  // BOM so Excel reads ₱, ñ and other characters correctly.
  const csv = "﻿" + [cols.join(","), ...recs.map((r) => cols.map((c) => cell(r[c])).join(","))].join("\r\n");
  download(`lanot-records-${today()}.csv`, new Blob([csv], { type: "text/csv" }));
}

/* ---------- backup and restore (records live only on this phone) ---------- */

async function backup() {
  const recs = await db.all();
  if (!recs.length) { toast("No records to back up yet."); return; }
  const data = { app: "lanot", version: 1, exported: new Date().toISOString(), records: recs };
  download(`lanot-backup-${today()}.json`, new Blob([JSON.stringify(data)], { type: "application/json" }));
  toast(`Backed up ${recs.length} record${recs.length === 1 ? "" : "s"}. Keep the file somewhere safe.`);
}

/** Accept only well-formed records; drop anything that isn't plain data. */
function cleanRecord(r) {
  if (!r || typeof r !== "object") return null;
  const str = (v, n = 200) => (typeof v === "string" ? v.slice(0, n) : "");
  if (!/^LN-[0-9A-F]{10}$/.test(r.id) || !str(r.grade) || isNaN(Date.parse(r.created))) return null;
  const num = (v) => (typeof v === "number" && isFinite(v) ? v : null);
  return {
    id: r.id, created: new Date(r.created).toISOString(), grade: str(r.grade, 10), license: str(r.license),
    establishment: str(r.establishment), municipality: str(r.municipality), lot: str(r.lot),
    weight_kg: num(r.weight_kg), length_ok: r.length_ok === true, notes: str(r.notes, 1000),
    ai_grade: str(r.ai_grade, 10) || null, ai_confidence: num(r.ai_confidence), ai_unsure: typeof r.ai_unsure === "boolean" ? r.ai_unsure : null,
    photo_ok: r.photo_ok === true, model: str(r.model) || null,
    thumb: typeof r.thumb === "string" && /^data:image\/(jpeg|png|webp);base64,[A-Za-z0-9+/=]+$/.test(r.thumb) ? r.thumb : "",
  };
}

async function restore(file) {
  if (!file) return;
  let list;
  try {
    const data = JSON.parse(await file.text());
    list = Array.isArray(data) ? data : data.records;
    if (!Array.isArray(list)) throw new Error("no records");
  } catch {
    toast("That file isn't a Lanot backup.");
    return;
  }
  const have = new Set((await db.all()).map((r) => r.id));
  let added = 0, skipped = 0;
  for (const raw of list) {
    const r = cleanRecord(raw);
    if (!r || have.has(r.id)) { skipped++; continue; }
    await db.put(r); have.add(r.id); added++;
  }
  await renderHome();
  toast(`Restored ${added} record${added === 1 ? "" : "s"}${skipped ? `; skipped ${skipped} already here or unreadable` : ""}.`);
}

/* ---------- wire up ---------- */

for (const id of ["camera", "gallery", "retakeInput"]) {
  $(id).addEventListener("change", (e) => onPhoto(e.target.files[0]).finally(() => (e.target.value = "")));
}
$("graderForm").addEventListener("submit", saveRecord);
$("back").addEventListener("click", () => show("home"));
$("newBundle").addEventListener("click", () => show("home"));
const closeMenu = () => document.querySelector(".menu").removeAttribute("open");
$("exportCsv").addEventListener("click", () => { closeMenu(); exportCsv(); });
$("backup").addEventListener("click", () => { closeMenu(); backup(); });
$("restore").addEventListener("change", (e) => { closeMenu(); restore(e.target.files[0]).finally(() => (e.target.value = "")); });
$("search").addEventListener("input", renderHome);
$("shareRecord").addEventListener("click", shareRecord);
$("printRecord").addEventListener("click", () => window.print());
$("deleteRecord").addEventListener("click", deleteRecord);
const openRecord = async (e) => {
  const li = e.target.closest("li[data-id]");
  if (!li || (e.type === "keydown" && e.key !== "Enter" && e.key !== " ")) return;
  e.preventDefault();
  const rec = await db.get(li.dataset.id);
  if (rec) renderRecord(rec);
};
$("records").addEventListener("click", openRecord);
$("records").addEventListener("keydown", openRecord);

// Offer "Install" where the browser supports it, so the app opens from the home screen like any other.
window.addEventListener("beforeinstallprompt", (e) => {
  e.preventDefault();
  state.installPrompt = e;
  $("install").hidden = false;
});
$("install").addEventListener("click", async () => {
  const p = state.installPrompt;
  if (!p) return;
  state.installPrompt = null;
  $("install").hidden = true;
  p.prompt();
});
window.addEventListener("appinstalled", () => toast("Lanot is installed. Open it from your home screen."));

if ("serviceWorker" in navigator && window.isSecureContext) navigator.serviceWorker.register("sw.js");
renderHome();
loadModel();
