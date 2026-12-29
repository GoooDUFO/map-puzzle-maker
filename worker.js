// Runs the Python pipeline (web/py/*.py) in Pyodide, off the main thread.
// Protocol: main posts {id, cmd, args}; worker replies {id, ok, result|error}.
// Progress goes out as {type: "status"|"log", text} with no id.
//
// Boot is split in two (py/boot.json): the core (numpy, shapely, pillow) is all that
// loading, matching and laying out need, so the page is usable after ~15MB. The build
// libraries (matplotlib for the letter outlines, networkx + lxml for 3MF, trimesh) are
// another ~13MB: they start downloading into the browser cache straight away, in
// parallel, and are installed on the first "warm" or "build" message.

const PYODIDE = "https://cdn.jsdelivr.net/pyodide/v0.29.3/full/";
importScripts(PYODIDE + "pyodide.js");
importScripts("https://cdn.jsdelivr.net/npm/earcut@2.2.4/dist/earcut.min.js");

const status = (text) => postMessage({ type: "status", text });
let py, app, boot, buildReady = null;

// download (not install) the build packages and their dependencies, so installing them
// later is a cache hit. jsDelivr serves them with a one-year cache lifetime.
async function prefetch(core) {
  try {
    const lock = await (await fetch(PYODIDE + "pyodide-lock.json")).json();
    const pk = lock.packages, have = new Set(), todo = [...boot.build];
    const skip = (n) => have.has(n) || core.has(n);
    while (todo.length) {
      const n = todo.pop().toLowerCase();
      if (skip(n) || !pk[n]) continue;
      have.add(n);
      todo.push(...pk[n].depends);
    }
    const urls = [...have].map((n) => PYODIDE + pk[n].file_name);
    urls.push(...boot.wheels.map((w) => new URL(w, location.href).href));
    await Promise.all(urls.map((u) => fetch(u).then((r) => r.arrayBuffer()).catch(() => {})));
  } catch {}
}

const ready = (async () => {
  status("Downloading Python…");
  const bootFile = fetch("py/boot.json", { cache: "no-cache" }).then((r) => r.json());
  py = await loadPyodide({ indexURL: PYODIDE });
  boot = await bootFile;
  // everything the core pulls in, so the prefetch skips it
  const core = new Set(["numpy", "shapely", "pillow"]);
  prefetch(core);
  status("Loading geometry libraries…");
  await py.loadPackage(boot.core, {
    messageCallback: (m) => /^Loading /.test(m) && status(m),
  });
  py.FS.mkdirTree("/py");
  await Promise.all(["webapp.py", "extrude_map.py", "verify_plate.py", "nest.py", "split.py"].map(async (f) => {
    const r = await fetch(`py/${f}`, { cache: "no-cache" });
    if (!r.ok) throw new Error(`could not load py/${f}`);
    py.FS.writeFile(`/py/${f}`, await r.text());
  }));
  status("Starting pipeline…");
  py.runPython('import sys; sys.path.insert(0, "/py")');
  app = py.pyimport("webapp");
  app.set_logger((t) => postMessage({ type: "log", text: t }));
  py.runPython("import nest, split");
  status("ready");
})();

// install the build libraries (once); fast when the prefetch already has them
function ensureBuild() {
  if (!buildReady) {
    buildReady = (async () => {
      const wheels = boot.wheels.map((w) => new URL(w, location.href).href);
      await py.loadPackage([...boot.build, ...wheels], { messageCallback: () => {} });
      py.runPython("import extrude_map, verify_plate, trimesh, matplotlib.pyplot");
      app.set_triangulator(self.earcut);
    })();
    buildReady.catch(() => (buildReady = null));
  }
  return buildReady;
}

onmessage = async (e) => {
  const { id, cmd, args } = e.data;
  try {
    await ready;
    if (cmd === "load") return reply(id, JSON.parse(app.load(args.text, args.nameProp)));
    if (cmd === "match") return reply(id, JSON.parse(app.match(args.quiz)));
    if (cmd === "prepare") return reply(id, JSON.parse(app.prepare(JSON.stringify(args))));
    if (cmd === "refine") return reply(id, JSON.parse(app.refine(args.seconds)));
    if (cmd === "warm") return reply(id, await ensureBuild());
    if (cmd === "build") {
      if (!buildReady) status("Loading 3D libraries…");
      await ensureBuild();
      status("Building plate…");
      const rep = JSON.parse(app.build(JSON.stringify(args)));
      const transfer = [];
      const grab = (p) => {
        const b = py.FS.readFile(p);
        transfer.push(b.buffer);
        return b;
      };
      rep.data = Object.fromEntries(Object.entries(rep.files).map(([k, p]) => [k, grab(p)]));
      rep.stlData = rep.stls.map((p) => ({ file: p.split("/").pop(), data: grab(p) }));
      return reply(id, rep, transfer);
    }
    throw new Error(`unknown command ${cmd}`);
  } catch (err) {
    const msg = String((err && err.message) || err);
    postMessage({ id, ok: false, error: msg, fatal: /fatal error|Pyodide already fatally failed/i.test(msg) });
  }
};

function reply(id, result, transfer = []) {
  postMessage({ id, ok: true, result }, transfer);
}
