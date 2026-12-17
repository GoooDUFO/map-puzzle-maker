// Time each pipeline stage in Node, the same calls the page makes.
//   npm i   (once, in this folder)
//   node bench.mjs <geojson> [--bed 180] [--packed] [--build] [--webdir ../] [--dump out/prefix]
// Prints one JSON line of seconds per stage plus a few results to compare between runs.
import { loadPyodide } from "pyodide";
import earcut from "earcut";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";

const argv = process.argv.slice(2);
const opt = (k, d) => { const i = argv.indexOf(k); return i >= 0 ? argv[i + 1] : d; };
const WEB = path.resolve(opt("--webdir", path.join(path.dirname(fileURLToPath(import.meta.url)), "..")));
const file = argv[0], bed = +opt("--bed", "180");
const T = {}, R = {};
const secs = (t) => +((performance.now() - t) / 1000).toFixed(2);

let t0 = performance.now();
const py = await loadPyodide();
T.pyodide = secs(t0);
// the worker's own boot sequence, if the page exposes one, else the classic package list
t0 = performance.now();
const boot = fs.existsSync(`${WEB}/py/boot.json`) ? JSON.parse(fs.readFileSync(`${WEB}/py/boot.json`, "utf8")) : null;
await py.loadPackage(boot ? boot.core : ["numpy", "shapely", "matplotlib", "networkx", "lxml", "micropip"], { messageCallback: () => {} });
T.core_packages = secs(t0);
py.FS.mkdirTree("/py");
for (const f of fs.readdirSync(`${WEB}/py`).filter((f) => f.endsWith(".py"))) py.FS.writeFile(`/py/${f}`, fs.readFileSync(`${WEB}/py/${f}`, "utf8"));
py.runPython('import sys; sys.path.insert(0, "/py")');
let app;
async function buildTools() {
  t0 = performance.now();
  if (boot) {
    await py.loadPackage(boot.build, { messageCallback: () => {} });
    for (const w of boot.wheels || []) {       // self-hosted pure-Python wheels
      const name = w.split("/").pop();
      py.FS.writeFile(`/tmp/${name}`, fs.readFileSync(`${WEB}/${w}`));
      py.runPython(`import zipfile, site; zipfile.ZipFile("/tmp/${name}").extractall(site.getsitepackages()[0])`);
    }
  } else {
    await py.runPythonAsync('import micropip\nawait micropip.install("trimesh==4.12.2")');
  }
  if (app) app.set_triangulator(earcut);
  T.build_tools = secs(t0);
}
// the old worker installed everything up front, before importing webapp
if (!boot) await buildTools();
t0 = performance.now();
app = py.pyimport("webapp");
app.set_logger(process.env.BENCH_LOG ? (t) => process.stderr.write(t) : () => {});
if (!boot) app.set_triangulator(earcut);
T.import_webapp = secs(t0);

const text = fs.readFileSync(file, "utf8");
t0 = performance.now();
app.load(text, "shapeName");
T.load = secs(t0);
t0 = performance.now();
const m = JSON.parse(app.match(""));
T.match = secs(t0);

const base = { assign: m.assign, bed_w: bed, bed_h: bed, margin: 2.5, island_mm2: 15, move_far: true, fill_holes: true, overrides: {} };
const prep = (k, extra) => {
  const t = performance.now();
  const r = JSON.parse(app.prepare(JSON.stringify({ ...base, ...extra })));
  T[k] = secs(t);
  return r;
};
const pm = prep("prep_map", { mode: "map" });
prep("prep_map_again", { mode: "map" });
Object.assign(R, { units: pm.units.length, map_scale: pm.scale, map_plate: pm.plate, moved: pm.moved.map((m) => [m.km, m.mm]) });
const victim = pm.units.map((u) => u.parts[0]).reduce((a, b) => (a.mm2 < b.mm2 ? a : b)).id;
prep("map_remove", { mode: "map", overrides: { [victim]: false } });

// the page keeps calling refine() between clicks until the search says it's done
const converge = (k, first) => {
  if (!app.refine) return first.scale;
  const t = performance.now();
  let scale = first.scale, n = 0;
  for (;;) {
    const r = JSON.parse(app.refine(0.4));
    n++;
    if (r.improved) scale = r.scale;
    if (!r.refining) break;
  }
  T[k] = +(T[k.replace("_final", "")] + secs(t)).toFixed(2);
  return scale;
};
if (argv.includes("--packed")) {
  const p = prep("prep_packed", { mode: "packed" });
  Object.assign(R, { packed_first: p.scale });
  R.packed_scale = converge("prep_packed_final", p);
  R.gain = +(100 * (R.packed_scale / p.map_scale - 1)).toFixed(1);
  const r = prep("packed_remove", { mode: "packed", overrides: { [victim]: false } });
  R.remove_first = r.scale;
  R.remove_scale = converge("packed_remove_final", r);
  R.restore_scale = prep("packed_restore", { mode: "packed" }).scale;
}

if (argv.includes("--build")) {
  if (boot) await buildTools();
  py.runPython("import extrude_map, verify_plate, trimesh");
  if (process.env.CAPTURE) {   // record every gap_shrink input, to replay one that crashes GEOS
    fs.writeFileSync(process.env.CAPTURE, "");
    py.globals.set("__cap", (t) => fs.appendFileSync(process.env.CAPTURE, t + "\n"));
    py.runPython(`
import extrude_map as _em, shapely as _sh
_orig = _em.gap_shrink
def _gs(g, all_regions, gap_r):
    __cap(_sh.to_wkb(g, hex=True) + " " + _sh.to_wkb(all_regions, hex=True) + " " + repr(gap_r))
    return _orig(g, all_regions, gap_r)
_em.gap_shrink = _gs`);
  }
  if (opt("--dump") && R.packed_scale) fs.writeFileSync(`${opt("--dump")}_scales.json`, JSON.stringify(R));
  for (const mode of argv.includes("--packed") ? ["map", "packed"] : ["map"]) {
    let p = JSON.parse(app.prepare(JSON.stringify({ ...base, mode })));
    if (app.refine && p.refining) {       // build the converged packing, as the old one-shot did
      for (;;) { const r = JSON.parse(app.refine(0.4)); if (r.improved) p = r; if (!r.refining) break; }
    }
    const t = performance.now();
    const rep = JSON.parse(app.build(JSON.stringify({ base: "b", target: p.target, thickness: 1.6, label_depth: 0.6, gap: 0.6, labels: true, min_glyph: 0.7 })));
    T["build_" + mode] = secs(t);
    R["tiles_" + mode] = rep.tiles.length;
    if (opt("--dump")) {
      fs.writeFileSync(`${opt("--dump")}_${mode}.json`, JSON.stringify({
        scale: p.scale, plate: p.plate, gap: rep.gap, pairs: rep.pairs, overlaps: rep.overlaps,
        bed_overlaps: rep.bed_overlaps, tiles: rep.tiles.map((r) => [r.tile, r.glyph, r.waist, r.area, r.extra]),
      }, null, 0));
    }
  }
}
console.log(JSON.stringify({ file: path.basename(file), ...T, ...R }));
