// Old packer vs new on the same pieces: best scale over time.
//   node packrace.mjs <geojson> --old <dir with old py/> [--bed 180] [--secs 15]
import { loadPyodide } from "pyodide";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
const argv = process.argv.slice(2);
const opt = (k, d) => { const i = argv.indexOf(k); return i >= 0 ? argv[i + 1] : d; };
const WEB = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..");
const OLD = opt("--old");
const py = await loadPyodide();
await py.loadPackage(["numpy", "shapely", "pillow"], { messageCallback: () => {} });
py.FS.mkdirTree("/old"); py.FS.mkdirTree("/new");
py.FS.writeFile("/old/nest_old.py", fs.readFileSync(`${OLD}/py/nest.py`, "utf8"));
py.FS.writeFile("/new/nest.py", fs.readFileSync(`${WEB}/py/nest.py`, "utf8"));
py.globals.set("TEXT", fs.readFileSync(argv[0], "utf8"));
py.globals.set("BED", +opt("--bed", "180"));
py.globals.set("SECS", +opt("--secs", "15"));
py.globals.set("PROF", argv.includes("--prof"));
py.runPython(`
import sys, json, math, time
sys.path[:0] = ["/old", "/new"]
import numpy as np, shapely
from shapely.geometry import shape
import nest_old, nest
# the pieces prepare would pack: every unit's parts, projected, main parts plus islands >= 15mm2 at map scale
gj = json.loads(TEXT)
units = {}
for f in gj["features"]:
    g = shape(f["geometry"])
    if not g.is_valid: g = shapely.make_valid(g)
    units.setdefault(f["properties"]["shapeName"], []).append(g)
from shapely.ops import unary_union
units = {k: unary_union(v) for k, v in units.items()}
b = np.array([g.bounds for g in units.values()])
k = math.cos(math.radians((b[:,1].min() + b[:,3].max()) / 2))
parts = []
for g in units.values():
    g = shapely.affinity.affine_transform(g, [k, 0, 0, 1, 0, 0])
    ps = sorted([p for p in getattr(g, "geoms", [g]) if p.geom_type == "Polygon"], key=lambda p: -p.area)
    parts.append(ps)
allp = [p for ps in parts for p in ps]
bb = np.array([p.bounds for p in allp])
uw = uh = BED - 5
lo = min(uw / (bb[:,2].max() - bb[:,0].min()), uh / (bb[:,3].max() - bb[:,1].min()))
polys = [p for ps in parts for i, p in enumerate(ps) if i == 0 or p.area * (lo * 1.5) ** 2 >= 15]
print(f"{len(polys)} pieces, lo {lo:.3f}")
# old: patch time to log improvements
t0 = time.time()
log = []
orig_attempt = nest_old._attempt
def spy(pieces, orders, bw, bh, scale, cells, clearance, fine, deadline):
    r = orig_attempt(pieces, orders, bw, bh, scale, cells, clearance, fine, deadline)
    if r is not None: log.append((time.time() - t0, scale))
    return r
nest_old._attempt = spy
s_old, *_ = nest_old.nest(polys, uw, uh, lo, clearance=0.8, budget=SECS)
best = 0; old_curve = []
for t, s in log:
    if s > best: best = s; old_curve.append((round(t, 2), round(s, 3)))
print("OLD", old_curve[-1] if old_curve else None, "curve", old_curve)
t0 = time.time()
import cProfile, pstats, io
pr = cProfile.Profile() if "--prof" in sys.argv else None
nr = nest.Nester(polys, uw, uh, lo, clearance=0.8)
if PROF: pr = cProfile.Profile(); pr.enable()
new_curve = []
while not nr.done and time.time() - t0 < SECS:
    if nr.step(0.25): new_curve.append((round(time.time() - t0, 2), round(nr.best[0], 3)))
if PROF:
    pr.disable(); out = io.StringIO(); pstats.Stats(pr, stream=out).sort_stats("tottime").print_stats(14); print(out.getvalue()[:4000])
print("NEW", new_curve[-1] if new_curve else None, "done" if nr.done else "cut", "attempts", nr.attempts, "curve", new_curve)
target = old_curve[-1][1] if old_curve else None
if target:
    hit = next((t for t, s in new_curve if s >= target * 0.999), None)
    print("NEW reaches OLD's final scale at", hit, "s")
`);
