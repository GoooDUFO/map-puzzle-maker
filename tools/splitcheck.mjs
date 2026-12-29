// Check splitting a map over several files, in Node, with the calls the page makes:
//   node splitcheck.mjs <geojson> [--files 3] [--bed 180 | --bed 250x210] [--mode map|packed] [--build] [--out dir]
// Prints timings and scales, and fails loudly if a piece leaves its bed, overlaps or goes missing.
import { loadPyodide } from "pyodide";
import earcut from "earcut";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";

const argv = process.argv.slice(2);
const opt = (k, d) => { const i = argv.indexOf(k); return i >= 0 ? argv[i + 1] : d; };
const WEB = path.join(path.dirname(fileURLToPath(import.meta.url)), "..");
const [bw, bh = bw] = opt("--bed", "180").split("x").map(Number);
const files = +opt("--files", "3"), modes = opt("--mode") ? [opt("--mode")] : ["map", "packed"], out = opt("--out");
const secs = (t) => +((performance.now() - t) / 1000).toFixed(2);
const name = path.basename(argv[0], ".geojson");
const say = (...a) => console.log(name, ...a);

const py = await loadPyodide();
const boot = JSON.parse(fs.readFileSync(`${WEB}/py/boot.json`, "utf8"));
await py.loadPackage(boot.core, { messageCallback: () => {} });
py.FS.mkdirTree("/py");
for (const f of fs.readdirSync(`${WEB}/py`).filter((f) => f.endsWith(".py"))) py.FS.writeFile(`/py/${f}`, fs.readFileSync(`${WEB}/py/${f}`, "utf8"));
py.runPython('import sys; sys.path.insert(0, "/py")');
const app = py.pyimport("webapp");
if (argv.includes("--build")) {
  await py.loadPackage(boot.build, { messageCallback: () => {} });
  for (const w of boot.wheels) {
    py.FS.writeFile("/tmp/w.whl", fs.readFileSync(`${WEB}/${w}`));
    py.runPython('import zipfile, site; zipfile.ZipFile("/tmp/w.whl").extractall(site.getsitepackages()[0])');
  }
  app.set_triangulator(earcut);
}
app.load(fs.readFileSync(argv[0], "utf8"), "shapeName");
const { assign } = JSON.parse(app.match(""));
const base = { assign, bed_w: bw, bed_h: bh, margin: 2.5, island_mm2: 15, move_far: true, fill_holes: true, overrides: {} };
const prep = (o) => JSON.parse(app.prepare(JSON.stringify({ ...base, ...o })));
let t = performance.now();
const one = prep({ mode: "map", files: 1 });
say(`one file: scale ${one.scale}, ${secs(t)}s, suggest`, JSON.stringify(one.suggest));

let bad = 0;
const fail = (m) => { bad++; say("FAIL", m); };
for (const mode of modes) {
  t = performance.now();
  let p = prep({ mode, files });
  const first = secs(t), s0 = p.scale;
  while (p.refining) {
    const r = JSON.parse(app.refine(0.4));
    if (r.improved) p = r;
    else p.refining = r.refining;
  }
  say(`${mode} x${files}: scale ${p.scale} (${(100 * (p.scale / one.scale - 1)).toFixed(0)}% bigger; first ${s0} in ${first}s, all ${secs(t)}s)`,
    p.files.map((f) => `${f.pieces}p ${f.size.join("x")}`).join(" | "), p.moved.length ? `moved ${p.moved.map((m) => `${m.units.slice(0, 3)} ${m.km}km`).join("; ").slice(0, 160)}` : "");
  if (mode === "map") p.files.forEach((f, i) => say(`   file ${i + 1}: ${f.units.join(", ")}`));
  for (const f of p.files) if (f.size[0] > bw - 5 + 0.15 || f.size[1] > bh - 5 + 0.15) fail(`file bigger than the bed: ${f.size}`);
  const placed = new Set(p.files.flatMap((f) => f.units));
  for (const u of one.units) if (!placed.has(u.name)) fail(`missing ${u.name}`);
  if (out) fs.writeFileSync(`${out}/${name}_${mode}${files}.json`, JSON.stringify(p));
  if (!argv.includes("--build")) continue;
  t = performance.now();
  const rep = JSON.parse(app.build(JSON.stringify({ base: name, target: p.target, thickness: 1.6, label_depth: 0.6, gap: 0.6, labels: true, min_glyph: 0.7 })));
  const [x0, y0, x1, y1] = rep.bed_extent;
  say(`   built in ${secs(t)}s: ${rep.tiles.length} tiles in ${rep.n_files} files, gap ${rep.gap}, faint ${rep.faint.length}, spacing ${rep.bed_spacing}, extent ${rep.bed_extent}`);
  if (rep.missing.length) say(`   too small to print: ${rep.missing}`);
  if (rep.overlaps.length) fail(`overlaps ${rep.overlaps}`);
  if (rep.bed_overlaps.length) fail(`bed overlaps ${rep.bed_overlaps}`);
  if (x0 < 0 || y0 < 0 || x1 > bw || y1 > bh) fail("a piece is off the bed");
  if (rep.n_files !== p.files.length) fail("file count");
  const units = new Set(rep.pieces.map((q) => q[1]));
  for (const u of one.units) if (!units.has(u.name) && !rep.missing.includes(u.name)) fail(`not built: ${u.name}`);
  if (out) for (const [k, f] of Object.entries(rep.files)) if (/^(back|plate)\d|^all/.test(k)) fs.writeFileSync(`${out}/${mode}_${f.split("/").pop().replace(/^back/, `${name}_back`)}`, py.FS.readFile(f));
}
say(bad ? `${bad} FAILED` : "ok");
process.exit(bad ? 1 : 0);
