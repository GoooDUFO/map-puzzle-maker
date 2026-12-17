// cProfile one pipeline call inside Pyodide.
//   node profile.mjs <geojson> <map|packed|load|build> [--webdir ../] [--bed 180] [--top 30]
import { loadPyodide } from "pyodide";
import earcut from "earcut";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";

const argv = process.argv.slice(2);
const opt = (k, d) => { const i = argv.indexOf(k); return i >= 0 ? argv[i + 1] : d; };
const WEB = path.resolve(opt("--webdir", path.join(path.dirname(fileURLToPath(import.meta.url)), "..")));
const [file, what] = argv;
const py = await loadPyodide();
await py.loadPackage(["numpy", "shapely", "matplotlib", "networkx", "lxml", "micropip"], { messageCallback: () => {} });
await py.runPythonAsync('import micropip\nawait micropip.install("trimesh==4.12.2")');
py.FS.mkdirTree("/py");
for (const f of fs.readdirSync(`${WEB}/py`).filter((f) => f.endsWith(".py"))) py.FS.writeFile(`/py/${f}`, fs.readFileSync(`${WEB}/py/${f}`, "utf8"));
py.runPython('import sys; sys.path.insert(0, "/py")');
const app = py.pyimport("webapp");
app.set_logger(() => {});
app.set_triangulator(earcut);
py.globals.set("TEXT", fs.readFileSync(file, "utf8"));
if (fs.existsSync("/private/tmp/claude-501/s/999955105097/scratchpad/stages.py")) py.FS.writeFile("/stages.py", fs.readFileSync("/private/tmp/claude-501/s/999955105097/scratchpad/stages.py", "utf8"));
py.globals.set("WHAT", what);
py.globals.set("BED", +opt("--bed", "180"));
py.globals.set("TOP", +opt("--top", "30"));
py.runPython(`
import cProfile, pstats, io, json, webapp
pr = cProfile.Profile()
def run(f, *a):
    pr.enable(); r = f(*a); pr.disable(); return r
if WHAT == "load": run(webapp.load, TEXT, "shapeName")
else: webapp.load(TEXT, "shapeName")
m = json.loads(webapp.match(""))
cfg = dict(assign=m["assign"], bed_w=BED, bed_h=BED, margin=2.5, island_mm2=15, move_far=True, fill_holes=True, overrides={})
if WHAT in ("map", "packed"):
    run(webapp.prepare, json.dumps(dict(cfg, mode=WHAT)))
elif WHAT == "stages":
    import time
    exec(open("/stages.py").read())
    p = json.loads(webapp.prepare(json.dumps(dict(cfg, mode="map"))))
    t = time.perf_counter()
    webapp.build(json.dumps(dict(base="b", target=p["target"], thickness=1.6, label_depth=0.6, gap=0.6, labels=True, min_glyph=0.7)))
    T["TOTAL"] = time.perf_counter() - t
    print("STAGES", {k: round(v, 2) for k, v in sorted(T.items(), key=lambda kv: -kv[1])})
elif WHAT == "build":
    p = json.loads(webapp.prepare(json.dumps(dict(cfg, mode="map"))))
    run(webapp.build, json.dumps(dict(base="b", target=p["target"], thickness=1.6, label_depth=0.6, gap=0.6, labels=True, min_glyph=0.7)))
s = io.StringIO()
pstats.Stats(pr, stream=s).sort_stats("cumulative").print_stats(int(TOP))
print(s.getvalue()[:9000])
`);
