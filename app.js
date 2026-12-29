import * as THREE from "three";
import { OrbitControls } from "three/addons/controls/OrbitControls.js";
import { STLLoader } from "three/addons/loaders/STLLoader.js";

const $ = (s) => document.querySelector(s);
// build-plate footprints (X x Y, mm) from the makers' published specs
const PRINTERS = {
  "Bambu Lab": [["A1 mini", 180, 180], ["A1", 256, 256], ["P1P", 256, 256], ["P1S", 256, 256],
    ["P2S", 256, 256], ["X1 Carbon", 256, 256], ["X1E", 256, 256], ["H2S", 340, 320], ["H2D (one nozzle)", 325, 320]],
  "Prusa": [["MINI+", 180, 180], ["MK3S+", 250, 210], ["MK4S", 250, 210], ["CORE One", 250, 220], ["XL", 360, 360]],
  "Creality": [["Ender-3 V3 SE", 220, 220], ["Ender-3 V3 KE", 220, 220], ["Ender-3 V3", 220, 220],
    ["K1 / K1C", 220, 220], ["K1 Max", 300, 300], ["K2 Plus", 350, 350]],
  "Elegoo": [["Neptune 4 / 4 Pro", 225, 225], ["Neptune 4 Plus", 320, 320], ["Neptune 4 Max", 420, 420],
    ["Centauri Carbon", 256, 256]],
  "Anycubic": [["Kobra 2 Neo", 220, 220], ["Kobra 3", 250, 250], ["Kobra S1", 250, 250]],
  "Sovol": [["SV06", 220, 220], ["SV08", 350, 350]],
  "Voron": [["2.4 (250)", 250, 250], ["2.4 (300)", 300, 300], ["2.4 (350)", 350, 350]],
};
const DEFAULT_PRINTER = "Bambu Lab|A1 mini";
const KEP = 10.5;     // mm2: smallest tile printed so far (Cambodia/Kep)
const FAINT = 0.7;    // mm: smallest engraved glyphs printed so far

const state = {
  text: null, nameProp: "shapeName", base: "puzzle",
  features: [], assign: [], quiz: [], notes: [],
  overrides: {}, prep: null, build: null,
};

// ------------------------------------------------------------------ worker RPC

let worker, seq = 0;
const pending = new Map();

function startWorker() {
  worker = new Worker("worker.js?v=10");
  worker.onmessage = (e) => {
    const m = e.data;
    if (m.type === "status") return setEngine(m.text);
    if (m.type === "log") return appendLog(m.text);
    const p = pending.get(m.id);
    if (!p) return;
    pending.delete(m.id);
    if (m.ok) p.resolve(m.result);
    else p.reject(Object.assign(new Error(m.error), { fatal: m.fatal }));
  };
  worker.onerror = (e) => setEngine(`Engine failed to start: ${e.message || "network error"}`, "bad");
}

function call(cmd, args) {
  return new Promise((resolve, reject) => {
    const id = ++seq;
    pending.set(id, { resolve, reject });
    worker.postMessage({ id, cmd, args });
  });
}

// a GEOS crash kills the interpreter; start a fresh one and reload the data into it
async function recover(err) {
  if (!err.fatal) return;
  worker.terminate();
  for (const p of pending.values()) p.reject(new Error("engine restarted"));
  pending.clear();
  startWorker();
  warmed = false;
  if (state.text) await call("load", { text: state.text, nameProp: state.nameProp });
}

function shortError(err) {
  const lines = String(err.message || err).trim().split("\n").filter(Boolean);
  return lines[lines.length - 1].replace(/^\w+Error: /, "");
}

function setEngine(text, kind) {
  const pill = $("#engine");
  const ready = text === "ready";
  pill.className = "pill " + (kind || (ready ? "ok" : "busy"));
  $("#engine-text").textContent = ready ? "Engine ready, running on this computer" : text;
}

function appendLog(text) {
  const log = $("#log");
  log.textContent += text;
  log.scrollTop = log.scrollHeight;
}

// ------------------------------------------------------------------ helpers

function palette(i, n) {   // same colours as extrude_map._palette
  const h = i / Math.max(n, 1), s = 0.55, v = 0.85;
  const k = Math.floor(h * 6), f = h * 6 - k;
  const p = v * (1 - s), q = v * (1 - f * s), t = v * (1 - (1 - f) * s);
  const [r, g, b] = [[v, t, p], [q, v, p], [p, v, t], [p, q, v], [t, p, v], [v, p, q]][k % 6];
  return `rgb(${Math.round(r * 255)},${Math.round(g * 255)},${Math.round(b * 255)})`;
}

const esc = (s) => String(s).replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" })[c]);
const fmt = (x, d = 1) => Number(x).toLocaleString(undefined, { maximumFractionDigits: d, minimumFractionDigits: d });
const safeName = (n) => n.replace(/ /g, "_").replace(/\//g, "-");
const debounce = (fn, ms) => { let t; return (...a) => { clearTimeout(t); t = setTimeout(() => fn(...a), ms); }; };

function show(el, on = true) { el.toggleAttribute("hidden", !on); }   // SVG elements have no .hidden property
function showError(el, msg) { el.textContent = msg || ""; show(el, !!msg); }

function selectTab(name) {
  document.querySelectorAll(".tabs button").forEach((b) => b.classList.toggle("on", b.dataset.tab === name));
  document.querySelectorAll(".pane").forEach((p) => show(p, p.id === `pane-${name}`));
  if (name === "model") viewer.resize();
}
document.querySelectorAll(".tabs button").forEach((b) => b.addEventListener("click", () => selectTab(b.dataset.tab)));

// ------------------------------------------------------------------ 1. source

// countries.json is built from geoBoundaries' own release list (releaseData/
// geoBoundariesOpen-meta.csv): [ISO3, name, {release: [levels]}]. Bundled with the site
// because the geoboundaries.org API is often down.
const countries = new Map();   // lower-case name or ISO -> ISO
const levels = new Map();      // ISO -> gbOpen levels, e.g. ["ADM0", "ADM1", "ADM2"]
fetch("countries.json")
  .then((r) => r.json())
  .then((list) => {
    const dl = $("#countries");
    for (const [iso, name, rel] of list) {
      countries.set(name.toLowerCase(), iso);
      countries.set(iso.toLowerCase(), iso);
      levels.set(iso, (rel.gbOpen || []).filter((l) => l !== "ADM0"));
      const o = document.createElement("option");
      o.value = name;
      o.label = iso;
      dl.append(o);
    }
  })
  .catch(() => {});   // the datalist is a nicety; typing an ISO3 code still works

function resolveIso(v) {
  v = v.trim();
  return countries.get(v.toLowerCase()) || (/^[a-z]{3}$/i.test(v) ? v.toUpperCase() : null);
}

// offer only the levels gbOpen actually has for the chosen country
$("#iso").addEventListener("input", () => {
  const iso = resolveIso($("#iso").value);
  const have = iso && levels.get(iso);
  if (!have || !have.length) return;
  const sel = $("#adm"), cur = sel.value;
  sel.innerHTML = have.map((l) => `<option>${l}</option>`).join("");
  sel.value = have.includes(cur) ? cur : have[0];
});

const GB = "https://media.githubusercontent.com/media/wmgeolab/geoBoundaries";

// gbOpen lives on GitHub's main branch, so it loads straight from the CDN. The other
// releases are only reachable through the geoBoundaries API, which names the commit
// the file sits at; media.githubusercontent.com serves that commit with CORS headers.
async function sourceUrls(rel, iso, adm) {
  if (rel === "gbOpen") {
    const base = `${GB}/main/releaseData/gbOpen/${iso}/${adm}/geoBoundaries-${iso}-${adm}`;
    return { geojson: base + ".geojson", meta: base + "-metaData.json" };
  }
  let info;
  try {
    const r = await fetch(`https://www.geoboundaries.org/api/current/${rel}/${iso}/${adm}/`, { signal: AbortSignal.timeout(20000) });
    if (r.status === 404) throw Object.assign(new Error("not found"), { status: 404 });
    info = await r.json();
  } catch (e) {
    if (e.status === 404) throw e;
    throw new Error(`the geoBoundaries server isn't responding, and ${rel} files are only available through it. Try gbOpen, or try again later.`);
  }
  if (!info || !info.gjDownloadURL) throw Object.assign(new Error("not found"), { status: 404 });
  const m = info.gjDownloadURL.match(/github\.com\/wmgeolab\/geoBoundaries\/raw\/([^/]+)\/(.+)$/);
  return { geojson: m ? `${GB}/${m[1]}/${m[2]}` : info.gjDownloadURL, meta: null, info };
}

// A few files are enormous (Canada's is 648 MB, more than a browser can hold as text). For
// those, geoBoundaries' own simplified copy sits next to the full one, and still has far
// more detail than a print can show.
const HUGE = 40e6;     // bytes

async function downloadBoundaries(url, onProgress) {
  try {
    return { text: await download(url, onProgress, HUGE) };
  } catch (e) {
    if (!e.tooBig) throw e;
    try {
      return { text: await download(url.replace(/\.geojson$/, "_simplified.geojson"), onProgress), fullSize: e.tooBig };
    } catch (e2) {
      if (e2.status !== 404 || e.tooBig > 400e6) throw e2;
      return { text: await download(url, onProgress) };     // no simplified copy: take the big one
    }
  }
}

async function download(url, onProgress, limit = Infinity) {
  const stop = new AbortController();
  const r = await fetch(url, { signal: stop.signal });
  if (!r.ok) throw Object.assign(new Error(`HTTP ${r.status}`), { status: r.status });
  const total = +r.headers.get("content-length") || 0;
  const tooBig = (size) => {
    stop.abort();
    return Object.assign(new Error("that file is too big for a browser"), { tooBig: size });
  };
  if (total > limit) throw tooBig(total);
  const reader = r.body.getReader();
  const chunks = [];
  let got = 0;
  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    chunks.push(value);
    got += value.length;
    if (got > limit) throw tooBig(got);
    onProgress(got, total);
  }
  return new TextDecoder().decode(await new Blob(chunks).arrayBuffer());
}

$("#fetch").addEventListener("click", async () => {
  const err = $("#source-error");
  const iso = resolveIso($("#iso").value);
  if (!iso) return showError(err, "Enter a country name from the list or a 3-letter ISO code.");
  showError(err, "");
  const rel = $("#release").value, adm = $("#adm").value;
  const btn = $("#fetch");
  btn.disabled = true;
  try {
    btn.textContent = "Finding file…";
    const src = await sourceUrls(rel, iso, adm);
    btn.textContent = "Downloading…";
    const metaP = src.meta
      ? fetch(src.meta).then((r) => (r.ok ? r.json() : null)).catch(() => null)
      : Promise.resolve(src.info || null);
    const { text, fullSize } = await downloadBoundaries(src.geojson, (got, total) => {
      btn.textContent = total ? `Downloading ${Math.round((100 * got) / total)}%` : `Downloading ${fmt(got / 1e6)} MB`;
    });
    await loadText(text, "shapeName", `${iso.toLowerCase()}_${adm.toLowerCase()}`, await metaP, fullSize);
  } catch (e) {
    showError(err, e.status === 404
      ? `geoBoundaries has no ${rel} ${adm} file for ${iso}. Try another release or level.`
      : `Couldn't load that: ${shortError(e)}`);
  } finally {
    btn.disabled = false;
    btn.textContent = "Load boundaries";
  }
});

$("#upload").addEventListener("change", async (e) => {
  const f = e.target.files[0];
  if (!f) return;
  showError($("#source-error"), "");
  if (f.size > 400e6) {
    e.target.value = "";
    return showError($("#source-error"), "That file is too big for a browser (the limit is about 400 MB). Simplify it first, for example at mapshaper.org.");
  }
  try {
    await loadText(await f.text(), "shapeName", f.name.replace(/\.(geo)?json$/i, ""), null);
  } catch (err) {
    showError($("#source-error"), `Couldn't read that file: ${shortError(err)}`);
  }
  e.target.value = "";
});
document.querySelector(".link").addEventListener("keydown", (e) => {
  if (e.key === "Enter" || e.key === " ") $("#upload").click();
});

async function loadText(text, nameProp, base, meta, fullSize) {
  setEngine("Reading boundaries…");
  let info;
  try {
    info = await call("load", { text, nameProp });
  } catch (e) {
    await recover(e);
    throw e;
  } finally {
    setEngine("ready");
  }
  Object.assign(state, { text, nameProp, base, features: info.features, overrides: {}, build: null });
  renderSourceInfo(info, meta, fullSize);
  resetSplit();
  await runMatch();
  ["#step-names", "#step-layout", "#step-build"].forEach((s) => show($(s)));
  show($("#downloads"), false);
  ["model", "check"].forEach((t) => (document.querySelector(`[data-tab=${t}]`).disabled = true));
  selectTab("layout");
}

function renderSourceInfo(info, meta, fullSize) {
  const el = $("#source-info");
  const verts = info.features.reduce((a, f) => a + f.verts, 0);
  const rows = [
    ["Regions", info.features.length],
    ["Detail", `${fmt(verts / info.features.length, 0)} points per region`],
  ];
  if (meta) rows.unshift(["Source", `${esc(meta.boundarySource)} (${esc(meta.boundaryYear)})`]);
  let html = rows.map(([k, v]) => `<div class="kv"><span>${k}</span><span>${v}</span></div>`).join("");
  const src = (meta && meta.boundarySource) || "";
  if (/natural earth/i.test(src) || verts / info.features.length < 150)
    html += `<div class="note warn">This file is coarse. For a small country, try gbHumanitarian.</div>`;
  if (/openstreetmap/i.test(src))
    html += `<div class="note">OpenStreetMap areas include lakes. If your quiz shows a big lake as water, it will print solid here.</div>`;
  if (fullSize) html += `<div class="note">The full file is over ${fmt(Math.floor(fullSize / 1e7) * 10, 0)} MB, so this is geoBoundaries' lighter version. The difference is too fine to see in a print.</div>`;
  if (info.wrapped) html += `<div class="note">This country crosses the 180° line; its eastern parts were shifted to sit next to the rest.</div>`;
  el.innerHTML = html;
  show(el);
}

// ------------------------------------------------------------------ 2. names

async function runMatch() {
  const m = await call("match", { quiz: $("#quiz").value });
  Object.assign(state, { assign: m.assign, quiz: m.quiz, notes: m.notes });
  $("#quiz-names").innerHTML = m.quiz.map((q) => `<option value="${esc(q)}">`).join("");
  renderFeatures();
  renderMatchSummary();
  schedulePrepare();
}

$("#match").addEventListener("click", () => runMatch().catch((e) => showError($("#source-error"), shortError(e))));

function renderFeatures() {
  const rows = state.features.map((f, i) => {
    const v = state.assign[i] || "";
    return `<tr><td class="src" title="${esc(f.name)}${f.parts > 1 ? ` · ${f.parts} parts` : ""}">${esc(f.name)}</td>
      <td><input data-i="${i}" value="${esc(v)}" list="quiz-names" placeholder="dropped" class="${v ? "" : "dropped"}" aria-label="Piece name for ${esc(f.name)}"></td>
      <td class="r">${fmt(f.km2, 0)}</td></tr>`;
  });
  $("#features tbody").innerHTML = rows.join("");
}

$("#features").addEventListener("input", (e) => {
  const i = e.target.dataset.i;
  if (i === undefined) return;
  state.assign[i] = e.target.value.trim();
  e.target.classList.toggle("dropped", !state.assign[i]);
  state.notes = [];
  renderMatchSummary();
  schedulePrepare();
});

function renderMatchSummary() {
  const pieces = [...new Set(state.assign.filter(Boolean))];
  let html = "";
  if (state.quiz.length) {
    const missing = state.quiz.filter((q) => !pieces.includes(q));
    const extra = pieces.filter((p) => !state.quiz.includes(p));
    const ok = !missing.length && !extra.length;
    html += `<div class="note ${ok ? "good" : "warn"}">${pieces.length} pieces · quiz has ${state.quiz.length}${ok ? " · every name matches" : ""}</div>`;
    if (missing.length) html += `<div class="note warn">Not matched yet: ${missing.map(esc).join(", ")}</div>`;
    if (extra.length) html += `<div class="note warn">Not in the quiz: ${extra.map(esc).join(", ")}</div>`;
  } else {
    html += `<div class="kv"><span>Pieces</span><span>${pieces.length}</span></div>`;
  }
  if (state.notes.length)
    html += `<details><summary>${state.notes.length} automatic change${state.notes.length > 1 ? "s" : ""}</summary><ul>${state.notes.map((n) => `<li>${esc(n)}</li>`).join("")}</ul></details>`;
  $("#match-summary").innerHTML = html;
}

// ------------------------------------------------------------------ 3. layout

// Requests are coalesced: at most one prepare is in flight, and a click that comes in
// meanwhile runs once it's back, with whatever the state is by then. Between clicks an
// optimized layout keeps improving in short refine() slices, so a click never waits more
// than one slice. Any newer prepare makes older replies stale (prepToken).
let prepToken = 0, prepBusy = false, prepAgain = false, refining = false, building = false;
let prepTimer = null;
const schedulePrepare = (ms = 250) => {
  clearTimeout(prepTimer);
  prepTimer = setTimeout(() => { prepTimer = null; runPrepare(); }, ms);
};
// settings keep the pieces you've removed or added back; only loading new data clears them
["#printer", "#bed-w", "#bed-h", "#margin", "#island", "#move", "#fill", "#mode", "#files"].forEach((s) =>
  $(s).addEventListener("input", () => schedulePrepare()));
$("#files").addEventListener("input", () => show($("#files-hint"), +$("#files").value > 1));
$("#mode").addEventListener("input", () => {
  suggestedFrom = null;             // picked by hand: a new country keeps it
  const packed = $("#mode").value === "packed";
  show($("#mode-hint"), packed);
  $("#move").disabled = packed;     // packing moves everything anyway
  $("#move").closest("label").style.opacity = packed ? 0.5 : "";
});

// Very large countries on a small bed: offer several files, packed. One click sets both;
// loading another country puts the arrangement back to what it was.
let suggestedFrom = null;
function setChoice(sel, value) {
  $(sel).value = value;
  $(sel).dispatchEvent(new Event("input"));
}

function renderSuggest(prep) {
  const s = prep.suggest, el = $("#suggest");
  show(el, !!s);
  if (!s) return;
  const why = s.big
    ? `This country is very large for a ${bedSize().join(" × ")} mm bed.`
    : `${s.tiny} tiles are too small to print well on one plate.`;
  el.innerHTML = `<p>${why} Split over ${s.files} files, the pieces would print about ${Math.round(s.gain_pct / 10) * 10}% bigger.</p>
    <button type="button" data-files="${s.files}">Split into ${s.files} optimized files</button>`;
}

$("#suggest").addEventListener("click", (e) => {
  const files = e.target.dataset && e.target.dataset.files;
  if (!files) return;
  const was = $("#mode").value;
  setChoice("#files", files);
  if (was !== "packed") {
    setChoice("#mode", "packed");
    suggestedFrom = was;
  }
});

function resetSplit() {
  if (suggestedFrom) setChoice("#mode", suggestedFrom);
  setChoice("#files", "1");
}

// printer picker: presets grouped by maker, plus a custom size; remembered per browser
(function initPrinters() {
  const sel = $("#printer");
  sel.innerHTML = Object.entries(PRINTERS).map(([maker, models]) =>
    `<optgroup label="${esc(maker)}">${models.map(([m, w, h]) =>
      `<option value="${esc(maker)}|${esc(m)}">${esc(maker)} ${esc(m)} · ${w} × ${h} mm</option>`).join("")}</optgroup>`,
  ).join("") + `<option value="custom">Custom size…</option>`;
  let saved = {};
  try { saved = JSON.parse(localStorage.getItem("printer") || "{}"); } catch {}
  sel.value = saved.id && [...sel.options].some((o) => o.value === saved.id) ? saved.id : DEFAULT_PRINTER;
  if (saved.w) $("#bed-w").value = saved.w;
  if (saved.h) $("#bed-h").value = saved.h;
  if (saved.margin != null) $("#margin").value = saved.margin;
  const sync = () => {
    show($("#custom-bed"), sel.value === "custom");
    try {
      localStorage.setItem("printer", JSON.stringify({ id: sel.value, w: +$("#bed-w").value, h: +$("#bed-h").value, margin: +$("#margin").value }));
    } catch {}
  };
  ["#printer", "#bed-w", "#bed-h", "#margin"].forEach((s) => $(s).addEventListener("input", sync));
  sync();
})();

function bedSize() {
  const v = $("#printer").value;
  if (v === "custom") return [Math.max(+$("#bed-w").value || 200, 40), Math.max(+$("#bed-h").value || 200, 40)];
  const [maker, model] = v.split("|");
  const hit = (PRINTERS[maker] || []).find(([m]) => m === model);
  return hit ? [hit[1], hit[2]] : [180, 180];
}

function printerName() {
  const v = $("#printer").value;
  return v === "custom" ? "custom" : v.replace("|", " ");
}

async function runPrepare() {
  if (!state.features.length) return;
  if (!state.assign.some(Boolean)) {
    $("#layout-info").innerHTML = `<div class="note warn">Every region is dropped. Give at least one a piece name.</div>`;
    return;
  }
  if (prepBusy) { prepAgain = true; return; }
  prepBusy = true;
  const token = ++prepToken;
  const mode = $("#mode").value;
  setEngine(mode === "packed" ? "Packing pieces…" : "Laying out…");
  let ok = false;
  try {
    const prep = await call("prepare", {
      assign: state.assign, bed_w: bedSize()[0], bed_h: bedSize()[1],
      margin: Math.max(+$("#margin").value || 0, 0), island_mm2: +$("#island").value || 0,
      move_far: $("#move").checked, fill_holes: $("#fill").checked, overrides: state.overrides, mode, files: +$("#files").value,
    });
    if (token === prepToken) {
      showPrep(prep);
      ok = true;
    }
  } catch (e) {
    $("#layout-info").innerHTML = `<div class="note bad">Layout failed: ${esc(shortError(e))}</div>`;
    await recover(e);
  } finally {
    prepBusy = false;
  }
  if (prepAgain) {
    prepAgain = false;
    return runPrepare();
  }
  if (token !== prepToken) return;
  setEngine(ok && state.prep.refining ? "Optimizing layout…" : "ready");
  if (ok) {
    if (state.prep.refining) refineLoop();
    else warmBuild();
  }
}

function showPrep(prep) {
  state.prep = prep;
  renderMap(prep);
  renderSuggest(prep);
  renderLayoutInfo(prep);
}

// keep improving an optimized layout while nothing else is waiting for the engine
async function refineLoop() {
  if (refining) return;
  refining = true;
  try {
    while (state.prep && state.prep.refining && !building && !prepBusy && !prepTimer) {
      const token = prepToken;
      const r = await call("refine", { seconds: 0.25 });
      if (token !== prepToken || building) return;
      if (r.improved) showPrep(r);
      else state.prep.refining = r.refining;
    }
  } catch (e) {
    await recover(e);
  } finally {
    refining = false;
  }
  if (state.prep && !state.prep.refining && !prepBusy && !prepTimer && !building) {
    renderLayoutInfo(state.prep);
    setEngine("ready");
    warmBuild();
  }
}

// install the 3D libraries while the user looks at the layout, so Build starts at once
let warmed = false;
function warmBuild() {
  if (warmed) return;
  warmed = true;
  call("warm", {}).catch(() => (warmed = false));
}

// several beds side by side, in the number of columns that shows them biggest
function bedGrid(n, bw, bh) {
  const box = $("#pane-layout").getBoundingClientRect();
  const ratio = box.width && box.height ? box.width / box.height : 1.3;
  const gap = Math.max(bw, bh) * 0.07, head = Math.max(bw, bh) * 0.09;
  let best = null;
  for (let cols = 1; cols <= n; cols++) {
    const rows = Math.ceil(n / cols);
    const w = cols * (bw + gap) - gap, h = rows * (bh + gap + head) - gap;
    const zoom = Math.min(ratio / w, 1 / h);
    if (!best || zoom > best.zoom) best = { zoom, cols, w, h };
  }
  best.at = (i) => [(i % best.cols) * (bw + gap), Math.floor(i / best.cols) * (bh + gap + head) + head];
  return { ...best, head };
}

function renderFiles(prep) {
  const svg = $("#map"), n = prep.units.length;
  const [bw, bh] = prep.bed;
  const grid = bedGrid(prep.files.length, bw, bh), pad = Math.max(bw, bh) * 0.03;
  svg.setAttribute("viewBox", `${-pad} ${-pad} ${grid.w + 2 * pad} ${grid.h + 2 * pad}`);
  const paths = prep.files.map(() => "");
  prep.units.forEach((u, i) => {
    for (const p of u.parts)
      if (p.d) paths[p.bed] += `<path d="${p.d}" class="${p.moved ? "moved" : "kept"}" fill="${palette(i, n)}" data-u="${i}" data-id="${esc(p.id)}"/>`;
  });
  svg.innerHTML = prep.files.map((f, i) => {
    const [x, y] = grid.at(i);
    return `<g transform="translate(${x} ${y})"><text class="bed-name" x="0" y="${-grid.head * 0.3}" font-size="${grid.head * 0.58}">File ${i + 1}</text>
      <rect class="bed" width="${bw}" height="${bh}" rx="${Math.max(bw, bh) * 0.01}" vector-effect="non-scaling-stroke"/>
      <g transform="translate(0 ${bh}) scale(1 -1)">${paths[i]}</g></g>`;
  }).join("");
}

function renderMap(prep) {
  const svg = $("#map");
  const n = prep.units.length;
  const [w, h] = prep.plate;
  const [bw, bh] = prep.bed;
  // the bed fills the view; the plate sits centred on it, as the slicer would place it
  const pad = Math.max(bw, bh) * 0.03;
  if (prep.files) renderFiles(prep);
  else svg.setAttribute("viewBox", `${-pad} ${-pad} ${bw + 2 * pad} ${bh + 2 * pad}`);
  let html = `<rect class="bed" x="0" y="0" width="${bw}" height="${bh}" rx="${Math.max(bw, bh) * 0.01}" vector-effect="non-scaling-stroke"/>`;
  html += `<g transform="translate(${(bw - w) / 2} ${bh - (bh - h) / 2}) scale(1 -1)">`;
  if (!prep.files) prep.units.forEach((u, i) => {
    const col = palette(i, n);
    for (const p of u.parts) {
      if (!p.d) continue;     // left out of a packed bed: it's only in the list
      const cls = p.kept ? (p.moved ? "moved" : "kept") : "dropped";
      html += `<path d="${p.d}" class="${cls}" fill="${col}" data-u="${i}" data-id="${esc(p.id)}"/>`;
    }
  });
  if (!prep.files) svg.innerHTML = html + "</g>";
  $("#bed-label").textContent = `${printerName()} bed, ${bw} × ${bh} mm${prep.files ? " each" : ""}`;
  $("#legend").classList.toggle("is-packed", prep.packed);
  show($("#empty"), false);
  show(svg);
  show($("#legend"));
}

function partOf(target) {
  const id = target.dataset && target.dataset.id;
  if (!id || !state.prep) return null;
  const u = state.prep.units[target.dataset.u];
  return { u, p: u.parts.find((p) => p.id === id) };
}

$("#map").addEventListener("pointermove", (e) => {
  const tip = $("#tip");
  const hit = partOf(e.target);
  if (!hit) return show(tip, false);
  const { u, p } = hit;
  const what = !p.kept ? "removed · click to add back" : p.moved ? "moved closer · click to remove" : "click to remove";
  tip.innerHTML = `<b>${esc(u.name)}</b><br>${fmt(p.mm2)} mm² · ${fmt(p.km2, 0)} km²<br>${what}`;
  const box = $("#pane-layout").getBoundingClientRect();
  tip.style.left = Math.min(e.clientX - box.left + 14, box.width - 250) + "px";
  tip.style.top = e.clientY - box.top + 14 + "px";
  show(tip);
});
$("#map").addEventListener("pointerleave", () => show($("#tip"), false));
$("#map").addEventListener("click", (e) => {
  const hit = partOf(e.target);
  if (!hit) return;
  togglePart(hit.p);
});

function togglePart(p) {
  const kept = state.prep.units.flatMap((u) => u.parts).filter((q) => q.kept);
  if (p.kept && kept.length === 1) {
    $("#layout-info").insertAdjacentHTML("afterbegin", `<div class="note warn">That's the last piece on the plate, so it stays.</div>`);
    return;
  }
  state.overrides[p.id] = !p.kept;
  show($("#tip"), false);
  schedulePrepare(30);
}

// everything left off the plate, biggest first; on a packed bed this is the only way back
function renderLeftOut(prep) {
  const out = prep.units.flatMap((u) => {
    const many = u.parts.length > 1;
    return u.parts.map((p, i) => ({ id: p.id, mm2: p.mm2, label: many && i ? `${u.name} (part ${i + 1})` : u.name, kept: p.kept }));
  }).filter((p) => !p.kept).sort((a, b) => b.mm2 - a.mm2);
  const el = $("#left-out");
  if (!out.length) return (el.innerHTML = "");
  const yours = out.filter((p) => state.overrides[p.id] === false);
  const auto = out.filter((p) => state.overrides[p.id] !== false);
  const chips = (list) => `<div class="chips">${list.slice(0, 40).map((p) =>
    `<button class="chip" data-id="${esc(p.id)}" title="${fmt(p.mm2)} mm²">${esc(p.label)}</button>`).join("")}</div>`;
  let html = "";
  if (yours.length) html += `<div>Removed by you</div>${chips(yours)}`;
  if (auto.length) html += `<details><summary>${auto.length} small part${auto.length > 1 ? "s" : ""} under ${esc($("#island").value)} mm² left out</summary>${chips(auto)}${auto.length > 40 ? `<p class="hint">Showing the 40 largest.</p>` : ""}</details>`;
  el.innerHTML = html;
}

$("#left-out").addEventListener("click", (e) => {
  const id = e.target.dataset && e.target.dataset.id;
  if (!id) return;
  const p = state.prep.units.flatMap((u) => u.parts).find((q) => q.id === id);
  if (p) togglePart(p);
});

function renderLayoutInfo(prep) {
  const rows = prep.files ? [
    ["Files", `${prep.files.length}, each for a ${prep.bed[0]} × ${prep.bed[1]} bed`],
    ["Assembled map", `${fmt(prep.assembled[0])} × ${fmt(prep.assembled[1])} mm`],
    ["Scale", `${fmt(prep.scale)} mm per degree`],
    ["Pieces", prep.units.filter((u) => u.parts.some((p) => p.kept)).length],
  ] : [
    [prep.packed ? "On the bed" : "Plate", `${fmt(prep.plate[0])} × ${fmt(prep.plate[1])} mm on a ${prep.bed[0]} × ${prep.bed[1]} bed`],
    ...(prep.packed ? [["Assembled map", `${fmt(prep.assembled[0])} × ${fmt(prep.assembled[1])} mm`]] : []),
    ["Scale", `${fmt(prep.scale)} mm per degree`],
    ["Pieces", prep.units.filter((u) => u.parts.some((p) => p.kept)).length],
  ];
  let html = rows.map(([k, v]) => `<div class="kv"><span>${k}</span><span>${v}</span></div>`).join("");
  if (prep.files) {
    const wanted = +$("#files").value;
    html += prep.pack_gain_pct > 3
      ? `<div class="note good">Tiles print ${fmt(prep.pack_gain_pct, 0)}% bigger than as a map on one plate</div>`
      : `<div class="note warn">Splitting barely helps here. The biggest region already sets the size.</div>`;
    if (prep.files.length < wanted) html += `<div class="note">Everything fits on ${prep.files.length} at this size, so there ${prep.files.length === 1 ? "is 1 file" : `are ${prep.files.length} files`}, not ${wanted}.</div>`;
    html += `<details><summary>What's in each file</summary>${prep.files.map((f, i) => `<p><b>File ${i + 1}</b> ${f.units.map(esc).join(", ")}</p>`).join("")}</details>`;
  } else if (prep.packed && prep.pack_gain_pct > 0.05)
    html += `<div class="note good">Tiles print ${fmt(prep.pack_gain_pct, 0)}% bigger than in the map layout</div>`;
  if (prep.packed && prep.refining)
    html += `<div class="note">Still looking for a bigger fit. Keep clicking or build any time; the best layout so far is shown.</div>`;
  if (prep.pack_failed)
    html += `<div class="note warn">Packing couldn't beat the map layout here, so this is ${prep.files ? "the map, split" : "still the map layout"}.</div>`;
  if (prep.turned) html += `<div class="note">The map fits bigger with the bed turned sideways. Rotate the plate 90° in your slicer.</div>`;
  for (const m of prep.moved)
    html += `<div class="note good">Moved ${esc(m.units.join(", "))} ${fmt(m.km, 0)} km closer</div>`;
  if (!prep.packed && !prep.files && prep.gain_pct > 0.05) html += `<div class="note good">Moving parts makes the whole print ${fmt(prep.gain_pct, 0)}% bigger</div>`;
  if (prep.filled_holes) html += `<div class="kv"><span>Holes filled</span><span>${prep.filled_holes}</span></div>`;
  const tiny = prep.units.filter((u) => u.mm2 > 0 && u.mm2 < KEP).sort((a, b) => a.mm2 - b.mm2);
  if (tiny.length)
    html += `<div class="note warn">${tiny.map((u) => `${esc(u.name)} (${fmt(u.mm2)} mm²)`).join(", ")} ${tiny.length > 1 ? "are" : "is"} smaller than the smallest tile printed so far (${KEP} mm²).</div>`;
  $("#layout-info").innerHTML = html;
  renderLeftOut(prep);
}

// ------------------------------------------------------------------ 4. build

$("#build").addEventListener("click", async () => {
  if (!state.prep) return;
  const btn = $("#build");
  btn.disabled = true;
  btn.textContent = "Building…";
  building = true;      // builds the layout on screen; the search stops here
  showError($("#build-error"), "");
  $("#log").textContent = "";
  selectTab("log");
  setEngine("Building plate…");
  try {
    const rep = await call("build", {
      base: state.base, target: state.prep.target,
      thickness: +$("#thickness").value || 1.6, label_depth: +$("#depth").value || 0.6,
      gap: +$("#gap").value, labels: $("#labels").checked, min_glyph: FAINT,
    });
    state.build = rep;
    renderDownloads(rep);
    renderCheck(rep);
    ["model", "check"].forEach((t) => (document.querySelector(`[data-tab=${t}]`).disabled = false));
    selectTab("model");
    viewer.load(rep, state.prep.units.map((u) => u.name), state.prep.bed);
  } catch (e) {
    showError($("#build-error"), `Build failed: ${shortError(e)}`);
    await recover(e);
  } finally {
    btn.disabled = false;
    btn.textContent = "Build plate";
    building = false;
    if (state.prep) {
      state.prep.refining = false;
      renderLayoutInfo(state.prep);
    }
    setEngine("ready");
  }
});

const urls = [];
function blobLink(data, type, name, label, cls = "") {
  const url = URL.createObjectURL(new Blob([data], { type }));
  urls.push(url);
  return `<a href="${url}" download="${esc(name)}" class="${cls}">${label}</a>`;
}

function renderDownloads(rep) {
  urls.splice(0).forEach((u) => URL.revokeObjectURL(u));
  const b = state.base;
  const n = rep.n_files || 1;
  const plates = n === 1
    ? blobLink(rep.data.plate, "model/3mf", `${b}_plate.3mf`, "Download plate (.3mf)", "main")
    : blobLink(rep.data.all, "application/zip", `${b}_${n}_files.zip`, `Download all ${n} files (.zip)`, "main") +
      Array.from({ length: n }, (_, i) =>
        blobLink(rep.data[`plate${i + 1}`], "model/3mf", `${b}_${i + 1}_of_${n}.3mf`, `File ${i + 1} (.3mf)`)).join("");
  $("#downloads").innerHTML = plates +
    blobLink(rep.data.zip, "application/zip", `${b}_stl.zip`, "STL per tile (.zip)") +
    blobLink(rep.data.geojson, "application/geo+json", `${b}_prepared.geojson`, "Prepared GeoJSON");
  show($("#downloads"));
  const backs = n === 1 ? [rep.data.back] : Array.from({ length: n }, (_, i) => rep.data[`back${i + 1}`]);
  $("#shots").innerHTML = backs.map((d, i) => {
    const url = URL.createObjectURL(new Blob([d], { type: "image/png" }));
    urls.push(url);
    return `<figure><img src="${url}" alt="Back of the plate, mirrored so the names read"><figcaption>${n > 1 ? `File ${i + 1}, back` : "Back"}, as you'll read it</figcaption></figure>`;
  }).join("");
}

function renderCheck(rep) {
  const t = rep.tiles;
  const minG = t.filter((r) => r.glyph > 0).reduce((a, r) => (r.glyph < a.glyph ? r : a), { glyph: 99 });
  const minW = t.reduce((a, r) => (r.waist < a.waist ? r : a), { waist: 99 });
  const extras = t.filter((r) => r.extra.length);
  const pretty = (s) => s.replace(/_/g, " ");
  let html = `<div class="kv"><span>Tiles</span><span>${t.length}</span></div>`;
  html += `<div class="kv"><span>Smallest label</span><span>${fmt(minG.glyph, 2)} mm · ${esc(pretty(minG.tile || ""))}</span></div>`;
  html += `<div class="kv"><span>Narrowest point</span><span>${fmt(minW.waist)} mm · ${esc(pretty(minW.tile))}</span></div>`;
  if (rep.gap) html += `<div class="kv"><span>Puzzle gaps${rep.packed ? ", assembled" : ""}</span><span>${rep.gap[0]}–${rep.gap[1]} mm across ${rep.pairs} pairs</span></div>`;
  html += rep.overlaps.length
    ? `<div class="note bad">Overlapping tiles: ${rep.overlaps.map(esc).join(", ")}</div>`
    : `<div class="note good">${rep.packed ? "Tiles fit together with no overlaps when assembled" : "No tiles overlap"}</div>`;
  if (rep.packed) {
    html += `<div class="kv"><span>Spacing on the bed</span><span>${rep.bed_spacing === null ? "1 mm or more" : `${rep.bed_spacing} mm at the closest`}</span></div>`;
    if (rep.bed_overlaps.length) html += `<div class="note bad">Touching on the bed: ${rep.bed_overlaps.map(esc).join(", ")}</div>`;
  }
  if (rep.missing.length) html += `<div class="note warn">Too small to print at this size, so left out: ${rep.missing.map(esc).join(", ")}</div>`;
  if (rep.faint.length) html += `<div class="note warn">Labels under ${FAINT} mm may print blank: ${rep.faint.map(pretty).map(esc).join(", ")}</div>`;
  if (extras.length) html += `<div class="note">${extras.length} tile${extras.length > 1 ? "s have" : " has"} extra loose pieces (islands or exclaves). They print unlabelled.</div>`;
  $("#check-summary").innerHTML = html;
  $("#check tbody").innerHTML = [...t].sort((a, b) => a.glyph - b.glyph).map((r) => `<tr>
    <td>${esc(pretty(r.tile))}</td>
    <td class="r ${r.glyph > 0 && r.glyph < FAINT ? "flag" : ""}">${r.glyph ? fmt(r.glyph, 2) : "none"}</td>
    <td class="r ${r.waist < 1 ? "flag-warn" : ""}">${fmt(r.waist)}</td>
    <td class="r">${fmt(r.area)}</td>
    <td>${r.extra.length ? r.extra.map((a) => fmt(a) + " mm²").join(", ") : ""}</td></tr>`).join("");
}

// ------------------------------------------------------------------ 3D viewer

const viewer = (() => {
  let renderer, scene, camera, controls, group, flipped = false;
  const el = $("#viewer");

  function init() {
    renderer = new THREE.WebGLRenderer({ antialias: true, alpha: true });
    renderer.setPixelRatio(Math.min(devicePixelRatio, 2));
    el.append(renderer.domElement);
    scene = new THREE.Scene();
    camera = new THREE.PerspectiveCamera(30, 1, 1, 5000);
    camera.up.set(0, 0, 1);
    controls = new OrbitControls(camera, renderer.domElement);
    controls.enableDamping = true;
    scene.add(new THREE.HemisphereLight(0xffffff, 0x8a8a80, 1.6));
    const key = new THREE.DirectionalLight(0xffffff, 1.6);
    key.position.set(-120, -160, 260);
    scene.add(key);
    const rake = new THREE.DirectionalLight(0xffffff, 0.8);   // low light shows the engraving
    rake.position.set(200, 80, 60);
    scene.add(rake);
    new ResizeObserver(resize).observe(el);
    (function loop() {
      requestAnimationFrame(loop);
      controls.update();
      renderer.render(scene, camera);
    })();
  }

  function resize() {
    if (!renderer || !el.clientWidth) return;
    renderer.setSize(el.clientWidth, el.clientHeight);
    camera.aspect = el.clientWidth / el.clientHeight;
    camera.updateProjectionMatrix();
  }

  function load(rep, unitNames, bed) {
    if (!renderer) init();
    if (group) {
      scene.remove(group);
      group.traverse((o) => { if (o.geometry) o.geometry.dispose(); if (o.material) o.material.dispose(); });
    }
    group = new THREE.Group();
    const loader = new STLLoader();
    const index = new Map(unitNames.map((n, i) => [safeName(n) + ".stl", i]));
    // a packed plate has one object per physical piece, coloured by its region
    for (const [file, unit] of rep.pieces || []) index.set(file, unitNames.indexOf(unit));
    // several files: lay the beds out side by side
    const n = rep.n_files || 1, grid = bedGrid(n, bed[0], bed[1]);
    const bedOf = new Map((rep.pieces || []).map(([file, , b]) => [file, b]));
    const box = new THREE.Box3();
    for (const s of rep.stlData) {
      const geo = loader.parse(s.data.buffer.slice(s.data.byteOffset, s.data.byteOffset + s.data.byteLength));
      const i = index.get(s.file) ?? 0;
      const mesh = new THREE.Mesh(geo, new THREE.MeshStandardMaterial({ color: palette(i, unitNames.length), roughness: 0.75 }));
      if (n > 1) {
        const [x, y] = grid.at(bedOf.get(s.file) || 0);
        geo.translate(x, -y, 0);
      }
      group.add(mesh);
      geo.computeBoundingBox();
      box.union(geo.boundingBox);
    }
    const c = box.getCenter(new THREE.Vector3());
    group.children.forEach((m) => m.position.sub(c));
    const pivot = new THREE.Group();
    pivot.add(group);
    scene.add(pivot);
    group = pivot;
    const w = box.max.x - box.min.x, h = box.max.y - box.min.y;
    flipped = false;
    $("#flip").textContent = "Show back";
    resize();
    // back off until the whole plate fits the view, then tilt ~30 degrees
    const half = Math.tan(THREE.MathUtils.degToRad(camera.fov) / 2);
    const d = 1.2 * Math.max(h / 2 / half, w / 2 / half / camera.aspect);
    camera.position.set(0, -d * 0.5, d * 0.87);
    controls.target.set(0, 0, 0);
    controls.update();
  }

  $("#flip").addEventListener("click", () => {
    if (!group) return;
    flipped = !flipped;
    group.rotation.y = flipped ? Math.PI : 0;   // flip left-right, like turning the tiles over
    $("#flip").textContent = flipped ? "Show front" : "Show back";
  });

  return { load, resize };
})();

// ------------------------------------------------------------------ go

startWorker();
