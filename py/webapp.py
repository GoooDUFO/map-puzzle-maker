"""Browser glue for the map-puzzle pipeline (runs inside Pyodide, in a web worker).

The heavy lifting is the same code as the desktop workflow: extrude_map.main() builds
the plate and verify_plate's checks measure it. This module adds the steps that were
done by hand per country:
  load()     parse a geoBoundaries GeoJSON, fix antimeridian wrap, summarise features
  match()    pair source names with a pasted quiz list; fold leftovers into a neighbour
  prepare()  merge units, fill enclave holes, drop small islands, move far parts to
             the spot that gives the largest print, and return an SVG-ready preview
  build()    run extrude_map + verify_plate and return the files

Every call takes and returns JSON strings so the JS side never touches Python objects.
"""
import difflib
import io
import json
import math
import os
import re
import sys
import time
import unicodedata
import zipfile

import numpy as np
import shapely
from shapely.affinity import translate
from shapely.geometry import MultiPolygon, Polygon, mapping, shape
from shapely.ops import unary_union

S = {"log": None}
KM_PER_DEG = 111.32
WORK = "/work"


# ---------------------------------------------------------------- helpers

def _parts(g):
    if g is None or g.is_empty:
        return []
    if g.geom_type == "Polygon":
        return [g]
    if g.geom_type in ("MultiPolygon", "GeometryCollection"):
        return [p for x in g.geoms for p in _parts(x)]
    return []


def _valid(g):
    if not g.is_valid:
        g = shapely.make_valid(g)
    return unary_union(_parts(g)) if g.geom_type == "GeometryCollection" else g


def _log(text):
    if S["log"] is not None:
        S["log"](text)


class _JsWriter(io.TextIOBase):
    def write(self, s):
        if s:
            _log(s)
        return len(s)


# ---------------------------------------------------------------- Pyodide workarounds
#
# GEOS is built without C++ exception catching in Pyodide, so a TopologyException is
# FATAL there (it kills the interpreter) instead of becoming a Python error — and GEOS's
# own robust-overlay fallback chain relies on catching them internally. So every overlay
# goes through fixed-precision snap rounding (robust for valid input, never needs the
# fallback), after invalid polygonal inputs are repaired. 1e-6 is ~10cm in degrees and far
# below anything printable in mm, so it never changes a result you could see. (1e-7 was
# too fine: unioning float32 STL triangles left hairline splits along shared edges.)
GRID = 1e-6


def _fix(g):
    if not isinstance(g, shapely.Geometry) or g.is_empty:
        return g
    if g.geom_type == "GeometryCollection":
        polys = _parts(g)
        return unary_union_raw(polys) if polys else g
    if g.geom_type in ("Polygon", "MultiPolygon") and not g.is_valid:
        polys = _parts(shapely.make_valid(g))
        return MultiPolygon(polys) if polys else Polygon()
    return g


def _install_safe_overlay():
    global unary_union_raw
    raw = {n: getattr(shapely, n) for n in ("difference", "intersection", "union", "symmetric_difference")}
    raw_all = shapely.union_all
    unary_union_raw = lambda gs: raw_all(gs, grid_size=GRID)  # noqa: E731

    def binary(name):
        orig = raw[name]

        def op(a, b, grid_size=None, **kw):
            return orig(_fix(a), _fix(b), grid_size=GRID if grid_size is None else grid_size, **kw)
        return op

    for n in raw:
        setattr(shapely, n, binary(n))

    def union_all(geoms, grid_size=None, axis=None, **kw):
        if isinstance(geoms, shapely.Geometry):
            geoms = [geoms]
        if axis is None:
            geoms = [_fix(g) for g in np.asarray(geoms, dtype=object).ravel() if g is not None]
        return raw_all(geoms, grid_size=GRID if grid_size is None else grid_size, axis=axis, **kw)

    shapely.union_all = union_all
    shapely.unary_union = union_all


def _vertex_labels(edges, n):
    """Connected-component label per vertex (the smallest vertex id in its component) for
    an (m, 2) edge array over n vertices: min-label propagation with pointer jumping, all
    numpy. Same partition as networkx's connected_components, a lot faster."""
    lab = np.arange(n)
    if len(edges) == 0:
        return lab
    a, b = edges[:, 0], edges[:, 1]
    while True:
        m = np.minimum(lab[a], lab[b])
        new = lab.copy()
        np.minimum.at(new, a, m)
        np.minimum.at(new, b, m)
        while True:                 # pointer jumping: follow labels to their roots
            nxt = new[new]
            if np.array_equal(nxt, new):
                break
            new = nxt
        if np.array_equal(new, lab):
            return lab
        lab = new


def _install_trimesh_patches():
    """Trimesh.body_count needs scipy.sparse (a ~13MB download just for this); count the
    connected bodies with a numpy labelling instead."""
    import trimesh

    def body_count(self):
        if len(self.faces) == 0:
            return 0
        e = np.asarray(self.edges_unique)
        if len(e) == 0:
            return 0
        lab = _vertex_labels(e, int(e.max()) + 1)
        return len(np.unique(lab[np.unique(e)]))

    trimesh.Trimesh.body_count = property(body_count)


try:
    import pyodide  # noqa: F401
    IN_PYODIDE = True
except ImportError:
    IN_PYODIDE = False
if IN_PYODIDE:
    _install_safe_overlay()


def set_logger(fn):
    S["log"] = fn


def set_triangulator(earcut):
    """trimesh needs a polygon triangulator; its usual engines (mapbox_earcut, triangle,
    manifold3d) are C extensions with no Pyodide build, so hand it the JS earcut.
    Called once the build libraries are in (they load after the page is usable)."""
    import trimesh
    from pyodide.ffi import to_js

    _install_trimesh_patches()

    def triangulate_polygon(polygon, triangle_args=None, engine=None, force_vertices=False, **kw):
        rings = [np.asarray(polygon.exterior.coords)[:-1, :2]]
        rings += [np.asarray(r.coords)[:-1, :2] for r in polygon.interiors]
        verts = np.vstack(rings).astype(np.float64)
        holes, n = [], len(rings[0])
        for r in rings[1:]:
            holes.append(n)
            n += len(r)
        idx = earcut(to_js(verts.ravel().tolist()), to_js(holes), 2).to_py()
        return verts, np.asarray(idx, dtype=np.int64).reshape(-1, 3)

    trimesh.creation.triangulate_polygon = triangulate_polygon


# ---------------------------------------------------------------- load

def load(text, name_prop="shapeName"):
    gj = json.loads(text)
    feats = []
    for f in gj.get("features", []):
        if not f.get("geometry"):
            continue
        g = _valid(shape(f["geometry"]))
        props = f.get("properties") or {}
        name = props.get(name_prop) or props.get("shapeName") or props.get("name") or f"Region {len(feats) + 1}"
        feats.append([str(name), g])
    if not feats:
        raise ValueError("no polygon features in that file")

    # antimeridian: a country straddling 180 deg (NZ's Chathams, Fiji) comes through
    # with parts near -180, so shift the western parts east by 360
    allb = np.array([g.bounds for _, g in feats])
    wrapped = allb[:, 2].max() - allb[:, 0].min() > 180
    if wrapped:
        for f in feats:
            f[1] = unary_union([translate(p, 360, 0) if p.bounds[2] < 0 else p for p in _parts(f[1])])

    S["src"] = feats
    for key in ("nesters", "active", "base", "prepared", "prepared_spec", "pack", "last_cfg"):
        S.pop(key, None)
    bs = np.array([g.bounds for _, g in feats])
    lat0 = (bs[:, 1].min() + bs[:, 3].max()) / 2.0
    S["k"] = k = math.cos(math.radians(lat0))
    rows = []
    for i, (n, g) in enumerate(feats):
        ps = _parts(g)
        rows.append({
            "i": i, "name": n, "parts": len(ps),
            "holes": sum(len(p.interiors) for p in ps),
            "km2": round(g.area * k * KM_PER_DEG ** 2, 1),
            "verts": sum(len(p.exterior.coords) + sum(len(r.coords) for r in p.interiors) for p in ps),
        })
    return json.dumps({"features": rows, "wrapped": bool(wrapped),
                       "bounds": [float(bs[:, 0].min()), float(bs[:, 1].min()),
                                  float(bs[:, 2].max()), float(bs[:, 3].max())]})


# ---------------------------------------------------------------- name matching

_FILLER = (r"\b(region|regions|province|provincia|provinces|department|departement|departamento|"
           r"governorate|district|county|parish|municipality|municipio|state|oblast|prefecture|"
           r"republic|autonomous|territory|division|city|of|de|del|la|le|les|el|des|du|the|and|y)\b")


def _norm(s):
    s = unicodedata.normalize("NFKD", s)
    s = "".join(c for c in s if not unicodedata.combining(c)).lower()
    s = re.sub(r"[^a-z0-9 ]+", " ", s)
    return " ".join(re.sub(_FILLER, " ", s).split())


def parse_quiz(text):
    text = re.sub(r"\(\s*\d+\s*\)\s*$", "", text.strip())
    out = []
    for tok in re.split(r"[,\n;]+", text):
        tok = tok.strip().strip(".")
        if tok and tok not in out:
            out.append(tok)
    return out


def _score(a, b):
    na, nb = _norm(a), _norm(b)
    if not na or not nb:
        return 0.0
    if na == nb:
        return 1.0
    r = difflib.SequenceMatcher(None, na, nb).ratio()
    if na in nb or nb in na:
        r = max(r, 0.9)
    return r


def match(quiz_text):
    """Assign each source feature an output name from the quiz list. Unmatched features
    (e.g. a capital city the quiz folds into its province) default to merging into the
    unit they share the longest border with; if they touch nothing, they're dropped."""
    src = S["src"]
    quiz = parse_quiz(quiz_text)
    assign = [None] * len(src)
    notes = []
    if not quiz:
        return json.dumps({"assign": [n for n, _ in src], "quiz": [], "missing": [], "notes": []})

    # ties on the normalised name (Tashkent city vs Tashkent Region both -> "tashkent")
    # are broken by the raw spelling
    pairs = sorted(((_score(q, n), difflib.SequenceMatcher(None, q.lower(), n.lower()).ratio(), qi, si)
                    for qi, q in enumerate(quiz) for si, (n, _) in enumerate(src)), reverse=True)
    used_q, used_s = set(), set()
    for sc, _raw, qi, si in pairs:
        if sc < 0.6:
            break
        if qi in used_q or si in used_s:
            continue
        used_q.add(qi)
        used_s.add(si)
        assign[si] = quiz[qi]
        if src[si][0] != quiz[qi]:
            notes.append(f"renamed {src[si][0]} -> {quiz[qi]}")

    for si, (n, g) in enumerate(src):
        if assign[si] is not None:
            continue
        best, best_len = None, 0.0
        edge = g.boundary
        tol = 1e-4
        for sj, (_, h) in enumerate(src):
            if assign[sj] is None or not g.buffer(tol).intersects(h):
                continue
            L = edge.intersection(h.buffer(tol)).length
            if L > best_len:
                best, best_len = assign[sj], L
        if best is not None and best_len > 0.15 * edge.length:
            assign[si] = best
            notes.append(f"merged {n} into {best} (shares {100 * best_len / edge.length:.0f}% of its border)")
        else:
            assign[si] = ""
            notes.append(f"dropped {n} (no quiz name matched)")
    missing = [q for qi, q in enumerate(quiz) if qi not in used_q]
    return json.dumps({"assign": assign, "quiz": quiz, "missing": missing, "notes": notes})


# ---------------------------------------------------------------- layout

def _fill_enclave_holes(units):
    """Fill holes no other unit occupies (foreign enclaves, lakes); keep holes another
    unit sits in, so that unit nests in like a puzzle piece (Vienna, Prague, Arima)."""
    out, filled = {}, 0
    for name, g in units.items():
        others = [h for m, h in units.items() if m != name]
        new = []
        for p in _parts(g):
            keep = []
            for r in p.interiors:
                hole = Polygon(r)
                occ = sum(hole.intersection(h).area for h in others if h.intersects(hole))
                if occ > 0.01 * hole.area:
                    keep.append(r)
                else:
                    filled += 1
            new.append(Polygon(p.exterior, keep))
        out[name] = unary_union(new)
    return out, filled


def _bbox(geoms):
    b = np.array([g.bounds for g in geoms])
    return b[:, 0].min(), b[:, 1].min(), b[:, 2].max(), b[:, 3].max()


def _place_group(fixed, fixed_bb, comp, comp_bb, clear_u, bw=1.0, bh=1.0, n=70):
    """Translation (dx, dy) for `comp` that gives the largest print on a bw x bh bed, i.e.
    minimises max(W / bw, H / bh) of the combined bbox, keeping `clear_u` from `fixed`.
    Among exact ties, the one nearest the true position wins (distance 0 = stay put).
    `fixed` and `comp` are simplified outlines; the bboxes are the exact ones."""
    cx0, cy0, cx1, cy1 = comp_bb
    cw, ch = cx1 - cx0, cy1 - cy0
    fx0, fy0, fx1, fy1 = fixed_bb
    fw, fh = fx1 - fx0, fy1 - fy0
    rel = max(fw / bw, fh / bh)          # the fixed part's fill of the bed, the floor
    span = max(fw, fh)
    ex, ey = max(0.0, rel * bw - fw) + clear_u, max(0.0, rel * bh - fh) + clear_u
    xs = np.linspace(fx0 - cw - ex, fx1 + ex, n)
    ys = np.linspace(fy0 - ch - ey, fy1 + ey, n)
    X, Y = (a.ravel() for a in np.meshgrid(xs, ys))
    X, Y = np.append(X, cx0), np.append(Y, cy0)

    # both outlines come pre-simplified by the caller (see _simple_union), to within
    # 0.4% of the fixed part's span, which is plenty for choosing where a part goes
    comp_s = comp
    guard = fixed.buffer(clear_u)
    shapely.prepare(guard)

    def pick(X, Y):
        W = np.maximum(fx1, X + cw) - np.minimum(fx0, X)
        H = np.maximum(fy1, Y + ch) - np.minimum(fy0, Y)
        score = np.round(np.maximum(W / bw, H / bh) / rel, 9)
        dist = np.hypot(X - cx0, Y - cy0)
        order = np.lexsort((dist, score))
        for chunk in np.array_split(order, max(1, len(order) // 400)):
            moved = [translate(comp_s, X[j] - cx0, Y[j] - cy0) for j in chunk]
            hit = shapely.intersects(guard, np.array(moved, dtype=object))
            for j, h in zip(chunk, hit):
                if not h:
                    return X[j], Y[j], score[j], dist[j]
        return cx0, cy0, None, 0.0

    bx, by, bs, _ = pick(X, Y)
    if bs is None:
        return 0.0, 0.0
    # refine near the winner: same score, closer to the true spot
    step_x, step_y = xs[1] - xs[0], ys[1] - ys[0]
    rx = np.linspace(bx - step_x, bx + step_x, 15)
    ry = np.linspace(by - step_y, by + step_y, 15)
    RX, RY = (a.ravel() for a in np.meshgrid(rx, ry))
    fx, fy, fs, _ = pick(np.append(RX, bx), np.append(RY, by))
    if fs is not None and fs <= bs:
        bx, by = fx, fy
    return bx - cx0, by - cy0


def _components(geoms, dist):
    """Groups of parts that lie within `dist` of each other (transitively): the parts whose
    `dist / 2` buffers would overlap. Index + distance test, no buffering or unions."""
    n = len(geoms)
    parent = list(range(n))

    def root(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i
    if n > 1:
        tree = shapely.STRtree(geoms)
        a, b = tree.query(geoms, predicate="dwithin", distance=dist)
        for i, j in zip(a.tolist(), b.tolist()):
            ri, rj = root(i), root(j)
            if ri != rj:
                parent[ri] = rj
    groups = {}
    for i in range(n):
        groups.setdefault(root(i), []).append(i)
    return list(groups.values())


def _base(assign, fill_holes):
    """Units merged from their sources, holes filled, projected and split into parts. The
    expensive part of prepare, and it only changes with the names or the hole setting,
    so it is kept between calls (every click and every settings change reuses it)."""
    key = (tuple(assign), bool(fill_holes))
    base = S.get("base")
    if base is not None and base["key"] == key:
        return base
    src = S["src"]
    order, groups = [], {}
    for (n, g), out in zip(src, assign):
        if not out:
            continue
        if out not in groups:
            order.append(out)
            groups[out] = []
        groups[out].append(g)
    units = {u: _valid(unary_union(groups[u])) for u in order}
    filled = 0
    if fill_holes:
        units, filled = _fill_enclave_holes(units)

    # project (equirectangular about the mid-latitude, same as extrude_map)
    bb = _bbox(list(units.values()))
    k = math.cos(math.radians((bb[1] + bb[3]) / 2.0))
    units = {u: shapely.affinity.affine_transform(g, [k, 0, 0, 1, 0, 0]) for u, g in units.items()}
    parts = {u: sorted(_parts(g), key=lambda p: -p.area) for u, g in units.items()}
    pid_geom = {f"{u}#{i}": p for u, ps in parts.items() for i, p in enumerate(ps)}
    allb = _bbox(list(pid_geom.values()))
    base = {"key": key, "order": order, "parts": parts, "geom": pid_geom, "filled": filled,
            "allb": allb, "bounds": {pid: g.bounds for pid, g in pid_geom.items()},
            "simple": {}, "hull": {}}
    S["base"] = base
    return base


def _simple(base, pid, tol):
    """A part simplified by about `tol` (never more), cached in ~19% tolerance steps."""
    key = (pid, math.floor(math.log(max(tol, 1e-15)) * 6))
    hit = base["simple"].get(key)
    if hit is None:
        t = math.exp(key[1] / 6)
        g = base["geom"][pid]
        hit = g.simplify(t, preserve_topology=True)
        if hit.is_empty:
            hit = g
        base["simple"][key] = hit
    return hit


def prepare(cfg_json):
    cfg = json.loads(cfg_json)
    assign = cfg["assign"]
    # usable bed: the printer's build plate minus a margin on every side
    margin = float(cfg.get("margin", 2.5))
    bed_w, bed_h = float(cfg.get("bed_w", 180)), float(cfg.get("bed_h", 180))
    uw, uh = max(bed_w - 2 * margin, 10.0), max(bed_h - 2 * margin, 10.0)
    island = float(cfg.get("island_mm2", 15))
    clear_mm = float(cfg.get("clearance_mm", 2.0))
    overrides = cfg.get("overrides", {})
    S["last_cfg"] = cfg_json

    # 1-2. merged, filled, projected units, split into parts (cached)
    base = _base(assign, cfg.get("fill_holes", True))
    order, parts, filled, pgeom, pbounds = base["order"], base["parts"], base["filled"], base["geom"], base["bounds"]

    def kept_ids(scale):
        ids = set()
        for u, ps in parts.items():
            for i, p in enumerate(ps):
                pid = f"{u}#{i}"
                if pid in overrides:
                    if overrides[pid]:
                        ids.add(pid)
                elif i == 0 or p.area * scale ** 2 >= island:
                    ids.add(pid)
        return ids

    def fit(x0, y0, x1, y1, bw, bh):
        return min(bw / max(x1 - x0, 1e-12), bh / max(y1 - y0, 1e-12))

    def bbox_of(pids, shifts=None):
        b = np.array([pbounds[pid] for pid in pids])
        if shifts is not None:
            d = np.array([shifts[pid] for pid in pids])
            b = b + np.column_stack((d, d))
        return b[:, 0].min(), b[:, 1].min(), b[:, 2].max(), b[:, 3].max()

    def layout(ids, scale, move, bw, bh):
        pids = sorted(ids)
        if not move:      # nothing moves: the bbox is all that's needed
            ext = bbox_of(pids)
            return None, {}, {0: (0.0, 0.0)}, fit(*ext, bw, bh), ext
        clear_u = clear_mm / scale
        # parts closer than the clearance travel together; the biggest group stays put
        comps = _components([pgeom[p] for p in pids], clear_u)
        comps = [[pids[i] for i in c] for c in comps]
        # rank as the buffered blobs would: area plus the clearance ring
        comps.sort(key=lambda c: -sum(pgeom[p].area + pgeom[p].length * clear_u / 2 for p in c))
        member = {pid: ci for ci, c in enumerate(comps) for pid in c}
        shifts = {0: (0.0, 0.0)}
        if len(comps) > 1:
            span0 = max(np.subtract(bbox_of(comps[0])[2:], bbox_of(comps[0])[:2]))
            tol = max(span0, 1e-9) * 0.004

            def outline(c, dx=0.0, dy=0.0):
                g = unary_union([_simple(base, p, tol) for p in c])
                return translate(g, dx, dy) if dx or dy else g
            fixed, fixed_bb = outline(comps[0]), bbox_of(comps[0])
            for ci in range(1, len(comps)):
                cbb = bbox_of(comps[ci])
                if move:
                    dx, dy = _place_group(fixed, fixed_bb, outline(comps[ci]), cbb, clear_u, bw, bh)
                else:
                    dx, dy = 0.0, 0.0
                shifts[ci] = (dx, dy)
                fixed = unary_union([fixed, outline(comps[ci], dx, dy)])
                fixed_bb = (min(fixed_bb[0], cbb[0] + dx), min(fixed_bb[1], cbb[1] + dy),
                            max(fixed_bb[2], cbb[2] + dx), max(fixed_bb[3], cbb[3] + dy))
        pshift = {pid: shifts[member[pid]] for pid in pids}
        ext = bbox_of(pids, pshift)
        return pshift, member, shifts, fit(*ext, bw, bh), ext

    move = bool(cfg.get("move_far", True))
    allb = base["allb"]

    def solve(bw, bh):
        scale = fit(*allb, bw, bh)
        ids = kept_ids(scale)
        for _ in range(4):
            res = layout(ids, scale, move, bw, bh)
            new_ids = kept_ids(res[3])
            scale = res[3]
            if new_ids == ids:
                break
            ids = new_ids
        return ids, res

    # a rectangular bed can take the map either way round (turn it in the slicer)
    best = None
    for bw, bh in {(uw, uh), (uh, uw)}:
        ids, res = solve(bw, bh)
        if best is None or res[3] > best[2][3] * (1 + 1e-9):
            best = (bw, bh, res, ids)
    bw, bh, (pshift, member, shifts, scale, ext), ids = best
    if pshift is None:
        pshift = {pid: (0.0, 0.0) for pid in ids}
    true_scale = layout(ids, scale, False, bw, bh)[3] if move else scale
    turned = (bw, bh) != (uw, uh)
    map_scale = scale
    assembled = None
    # where each kept part goes, as an affine map from planar units to plate mm (before
    # the final shift that puts the plate's corner at the origin)
    xform = {pid: (scale, 0.0, pshift[pid][0] * scale, pshift[pid][1] * scale) for pid in ids}

    # optimized arrangement: same pieces at one shared scale, packed across the bed
    S["pack"] = None
    packed = refining = False
    if cfg.get("mode") == "packed":
        # a bigger scale lifts more islands over the mm2 filter; each round fits them
        # into the packing it has (same scale) or, if they don't fit, packs afresh
        kept, nr = ids, None
        for _ in range(4):
            nr = _nester(base, kept, map_scale, uw, uh)
            if nr.best is None:
                break
            again = kept_ids(nr.best[0])
            if again == kept:
                break
            kept = again
        if nr is not None and nr.best is not None:
            s_, tr, _cells = nr.best
            names, cs = nr.names, nr.centres
            refining = not nr.done
            matrix = {}
            for pid, (deg, tx, ty), (cx, cy) in zip(names, tr, cs):
                a = math.radians(deg)
                co, si = math.cos(a), math.sin(a)
                matrix[pid] = (co, si, s_ * (-co * cx + si * cy) + tx, s_ * (-si * cx - co * cy) + ty)
            ids, member, shifts = set(names), {}, {0: (0.0, 0.0)}
            scale, turned = s_, False
            xform = {pid: (s_ * m[0], s_ * m[1], m[2], m[3]) for pid, m in matrix.items()}
            ab = bbox_of(names)
            assembled = [round((ab[2] - ab[0]) * s_, 1), round((ab[3] - ab[1]) * s_, 1)]
            S["pack"] = {"scale": s_, "matrix": matrix, "parts": {pid: pgeom[pid] for pid in names}}
            packed = True

    def place(g, pid):
        a, b, xo, yo = xform[pid]
        return shapely.affinity.affine_transform(g, [a, -b, b, a, xo, yo])

    # 3. the prepared units (planar, projected degrees) for extrude_map; packed tiles are
    # cut at their true positions, so they still mate, then moved. Built only on demand.
    S["prepared"] = None
    S["prepared_spec"] = [(u, [(f"{u}#{i}", (0.0, 0.0) if packed else pshift[f"{u}#{i}"])
                               for i in range(len(parts[u])) if f"{u}#{i}" in ids]) for u in order]
    S["scale"] = scale

    # 4. preview geometry in plate mm (y up; the JS flips it). Outlines are drawn at
    # 0.12mm detail; simplifying before the move is the same as after (it is a similarity)
    tol = 0.12 / scale
    if packed:    # exact extent: a rotated part's bounds are its convex hull's bounds
        hull = base["hull"]
        b = np.array([place(hull.setdefault(pid, pgeom[pid].convex_hull), pid).bounds for pid in ids])
        x0, y0, x1, y1 = b[:, 0].min(), b[:, 1].min(), b[:, 2].max(), b[:, 3].max()
    else:
        x0, y0, x1, y1 = (v * scale for v in ext)

    def path(pid, kept):
        g = _simple(base, pid, tol)
        if kept:
            g = place(g, pid)
        else:
            g = shapely.affinity.affine_transform(g, [scale, 0, 0, scale, 0, 0])
        g = translate(g, -x0, -y0)
        d = []
        for p in _parts(g):
            for r in [p.exterior, *p.interiors]:
                c = np.asarray(r.coords)
                d.append("M" + "L".join(f"{x:.2f},{y:.2f}" for x, y in c) + "Z")
        return "".join(d)

    moved_groups = {}
    for ci, (dx, dy) in shifts.items():
        if ci and (abs(dx) > 1e-12 or abs(dy) > 1e-12):
            names = sorted({pid.rsplit("#", 1)[0] for pid, c in member.items() if c == ci})
            moved_groups[ci] = {"units": names, "km": round(math.hypot(dx, dy) * KM_PER_DEG, 1),
                                "mm": round(math.hypot(dx, dy) * scale, 1)}
    out_units = []
    for ui, u in enumerate(order):
        ps = []
        for i, p in enumerate(parts[u]):
            pid = f"{u}#{i}"
            kept = pid in ids
            ci = member.get(pid)
            ps.append({"id": pid, "kept": kept, "main": i == 0,
                       "moved": bool(kept and ci in moved_groups),
                       "mm2": round(p.area * scale ** 2, 1),
                       "km2": round(p.area * KM_PER_DEG ** 2, 1),
                       # a left-out part has nowhere to be drawn on a packed bed
                       "d": path(pid, kept) if kept or not packed else ""})
        out_units.append({"name": u, "parts": ps,
                          "mm2": round(sum(p.area for i, p in enumerate(parts[u])
                                           if f"{u}#{i}" in ids) * scale ** 2, 1)})
    return json.dumps({
        "units": out_units,
        "plate": [round(x1 - x0, 1), round(y1 - y0, 1)],
        "target": round(max(x1 - x0, y1 - y0), 3),
        "packed": packed, "pack_failed": cfg.get("mode") == "packed" and not packed,
        "refining": refining,
        "assembled": assembled, "map_scale": round(map_scale, 3),
        "pack_gain_pct": round(100 * (scale / map_scale - 1), 1),
        "bed": [bed_h, bed_w] if turned else [bed_w, bed_h], "turned": turned,
        "scale": round(scale, 3), "true_scale": round(true_scale, 3),
        "gain_pct": round(100 * (scale / true_scale - 1), 1),
        "moved": list(moved_groups.values()),
        "filled_holes": filled,
        "dropped": sum(1 for u in out_units for p in u["parts"] if not p["kept"]),
    })


# ---------------------------------------------------------------- packing, in slices

PACK_LIMIT = 25.0     # seconds of search per piece set; the old one-shot budget was 15


def _nester(base, kept, lo, uw, uh):
    """The packing search for this exact set of pieces, created on first use and kept, so
    undoing a click is instant. A new set starts from the best packing already found for
    a related set at the same settings: a superset minus the extra pieces (a removal) is
    still valid as it is; a subset gets the missing pieces fitted into its free space (an
    island the bigger scale lets in, a piece put back). Either way the answer is there at
    once and the search only looks above it."""
    import nest

    nesters = S.setdefault("nesters", {})
    sig = (base["key"], uw, uh)
    names = tuple(sorted(kept))
    key = (sig, names)
    nr = nesters.get(key)
    if nr is None:
        want = set(names)
        sup = sub = None
        for (sg, ks), other in nesters.items():
            if sg != sig or other.best is None:
                continue
            have = set(ks)
            if want <= have and (sup is None or other.best[0] > sup[1].best[0]):
                sup = (ks, other)
            elif have < want and (sub is None or other.best[0] > sub[1].best[0]):
                sub = (ks, other)
        start = None
        for found in (sup, sub):
            if found is not None:
                ks, other = found
                idx = {n: i for i, n in enumerate(ks)}
                scale, tr, cells = other.best
                start = (scale, [tr[idx[n]] if n in idx else None for n in names], cells)
                break
        # one tolerance per map, so every search draws a part the same way
        tol = 0.1 * max(base["allb"][2] - base["allb"][0], base["allb"][3] - base["allb"][1]) / 175.0
        nr = nest.Nester([base["geom"][p] for p in names], uw, uh, lo, clearance=0.8,
                         start=start, limit=PACK_LIMIT, tol=tol)
        how = (" (from the last packing)" if nr.best is not None and start is not None
               and all(t is not None for t in start[1])
               else f" ({nr.extended} fitted into the last packing)" if nr.extended else "")
        _log(f"packing {len(names)} pieces{how}...\n")
        nr.names = list(names)
        nesters[key] = nr
        # show something good straight away: a fresh search gets a short first slice
        t0 = time.time()
        fresh = nr.best is None
        while not nr.done and (nr.best is None or (fresh and time.time() - t0 < 0.6)):
            nr.step(0.2)
    S["active"] = key
    return nr


def refine(seconds=0.4):
    """Run the active packing search a little longer. Returns a fresh prepare() result when
    the packing got bigger, else {"improved": false, "refining": <still searching>}."""
    nr = S.get("nesters", {}).get(S.get("active"))
    if nr is None or nr.done or S.get("last_cfg") is None:
        return json.dumps({"improved": False, "refining": False})
    if not nr.step(float(seconds)):
        return json.dumps({"improved": False, "refining": not nr.done})
    out = json.loads(prepare(S["last_cfg"]))
    out["improved"] = True
    return json.dumps(out)


def _prepared():
    """The prepared units for the build, from the spec the last prepare() left."""
    if S.get("prepared") is None:
        geom = S["base"]["geom"]
        prepared = []
        for u, spec in S["prepared_spec"]:
            ps = [translate(geom[pid], dx, dy) if dx or dy else geom[pid] for pid, (dx, dy) in spec]
            if ps:
                prepared.append((u, unary_union(ps)))
        S["prepared"] = prepared
    return S["prepared"]


# ---------------------------------------------------------------- build + verify

def _clear(path):
    if os.path.isdir(path):
        for root, dirs, files in os.walk(path, topdown=False):
            for f in files:
                os.remove(os.path.join(root, f))
            for d in dirs:
                os.rmdir(os.path.join(root, d))


def _build_packed(cfg, outdir, base, min_area):
    """The packed plate: cut every tile exactly as the map layout would (true positions,
    neighbour-aware gap, so the tiles still mate), then rotate and move each physical
    piece to its spot on the bed. Each piece is its own object and carries the name,
    since a loose island no longer sits beside the tile it belongs to."""
    from types import SimpleNamespace

    import extrude_map as em
    import trimesh

    pack = S["pack"]
    s = pack["scale"]
    aff = shapely.affinity.affine_transform
    pre = 0.2 / s
    mm = {}
    for unit, g in S["prepared"]:
        gm = aff(g.simplify(pre, preserve_topology=True), [s, 0, 0, s, 0, 0]).simplify(0.3, preserve_topology=True)
        mm[unit] = gm if gm.is_valid else _fix(gm)
    everything = unary_union(list(mm.values()))
    gap_r = float(cfg.get("gap", 0.6)) / 2.0
    thick, depth = float(cfg.get("thickness", 1.6)), float(cfg.get("label_depth", 0.6))
    args = SimpleNamespace(labels=bool(cfg.get("labels", True)), min_glyph=float(cfg.get("min_glyph", 0.7)),
                           label_fit=0.8, label_max_h=14.0)
    colors = em._palette(len(S["prepared"]))
    abbrev = em.make_abbrev_map([])
    scene = trimesh.Scene()
    os.makedirs(f"{outdir}/stl", exist_ok=True)
    assembled, on_bed, pieces = {}, {}, []
    for ui, (unit, _) in enumerate(S["prepared"]):
        polys = [p for p in _parts(_safe_gap_shrink(mm[unit], everything, gap_r)) if p.area >= min_area]
        if not polys:
            print(f"  ! {unit}: all parts below min-area, skipped")
            continue
        assembled[unit] = unary_union(polys)
        # a part the gap shrink split in two stays together: both follow that part's move
        sources = [pid for pid in pack["matrix"] if pid.rsplit("#", 1)[0] == unit]
        src_mm = {pid: aff(pack["parts"][pid], [s, 0, 0, s, 0, 0]) for pid in sources}
        groups = {}
        for poly in polys:
            rp = poly.representative_point()
            groups.setdefault(min(sources, key=lambda pid: src_mm[pid].distance(rp)), []).append(poly)
        ranked = sorted(groups.items(), key=lambda kv: -sum(p.area for p in kv[1]))
        safe = unit.replace(" ", "_").replace("/", "-")
        for k, (pid, ps) in enumerate(ranked):
            co, si, ex, ey = pack["matrix"][pid]
            moved = [aff(p, [co, -si, si, co, ex, ey]) for p in ps]
            text = em.resolve_label(unit, moved, args, abbrev)
            try:
                mesh = em.build_labeled_tile(moved, text, thick, depth, args.label_fit, args.label_max_h)
            except Exception as exc:
                print(f"    ! tile build failed for {unit} ({exc}); falling back to plain extrusion")
                ms = [trimesh.creation.extrude_polygon(p, height=thick) for p in moved]
                mesh = trimesh.util.concatenate(ms) if len(ms) > 1 else ms[0]
            mesh.visual.face_colors = colors[ui]
            name = safe if k == 0 else f"{safe}_{k + 1}"
            mesh.export(f"{outdir}/stl/{name}.stl")
            scene.add_geometry(mesh, geom_name=name)
            on_bed[name] = unary_union(moved)
            pieces.append([f"{name}.stl", unit])
    scene.export(f"{outdir}/{base}_plate.3mf")
    print(f"\nexported {outdir}/{base}_plate.3mf with {len(pieces)} pieces at {s:.2f} mm per degree")
    em._preview(scene, f"{outdir}/{base}_preview.png", 180, base)
    return assembled, on_bed, pieces


def _geojson_text(named):
    """json.dump of the FeatureCollection, byte for byte, without walking a million floats
    through the pure-Python encoder (that alone took seconds on a big map)."""
    def ring(r):
        return "[" + ", ".join(f"[{x!r}, {y!r}]" for x, y in np.asarray(r.coords)[:, :2].tolist()) + "]"

    def poly(p):
        return "[" + ", ".join(ring(r) for r in (p.exterior, *p.interiors)) + "]"

    feats = []
    for n, g in named:
        if g.geom_type == "Polygon":
            geom = '{"type": "Polygon", "coordinates": ' + poly(g) + "}"
        else:
            geom = '{"type": "MultiPolygon", "coordinates": [' + ", ".join(poly(p) for p in g.geoms) + "]}"
        feats.append('{"type": "Feature", "properties": {"shapeName": ' + json.dumps(n) + '}, "geometry": ' + geom + "}")
    return '{"type": "FeatureCollection", "features": [' + ", ".join(feats) + "]}"


def _safe_gap_shrink(g, all_regions, gap_r):
    """extrude_map.gap_shrink (mm), with the neighbours' outline simplified by 1 micron
    before the mitred buffer. Pyodide's GEOS 3.12 can throw "assigned depths do not match"
    on the near-collinear vertices an overlay leaves (Haiti packed at 88.3 mm/deg), and
    that is fatal here; the simplify removes them and moves nothing you could print.
    Used for the packed plate only: the map build keeps extrude_map's own, because label
    fitting is chaotic enough that even this flips some labels (Romania/Alba 6.0 -> 3.4mm)
    and the map output should stay exactly what the desktop script makes."""
    others = all_regions.difference(g)
    if others.is_empty:
        return g
    return g.difference(others.simplify(0.001, preserve_topology=True).buffer(gap_r, join_style=2))


def build(cfg_json):
    import extrude_map
    import verify_plate

    cfg = json.loads(cfg_json)
    scale = S["scale"]
    _prepared()
    base = re.sub(r"[^A-Za-z0-9_-]+", "_", cfg.get("base", "puzzle")).strip("_") or "puzzle"
    outdir = f"{WORK}/out"
    os.makedirs(WORK, exist_ok=True)
    _clear(outdir)

    # the prepared GeoJSON is a download; extrude_map gets the same geometry in memory
    # (a JSON round trip is exact, so this is what it would have read back)
    src = f"{WORK}/{base}.geojson"
    with open(src, "w") as f:
        f.write(_geojson_text(S["prepared"]))
    extrude_map.load_regions = lambda path, name_prop: [(n, g) for n, g in S["prepared"]]
    # the top-down preview PNG isn't shown anywhere (the page has a live 3D view)
    extrude_map._preview = lambda *a, **k: None

    smallest = min(p.area for _, g in S["prepared"] for p in _parts(g)) * scale ** 2
    min_area = min(float(cfg.get("min_area", 5)), 0.5 * smallest)
    argv = ["extrude_map.py", "--geojson", src, "--planar",
            "--target", str(cfg.get("target", 175)),
            "--thickness", str(cfg.get("thickness", 1.6)),
            "--label-depth", str(cfg.get("label_depth", 0.6)),
            "--gap", str(cfg.get("gap", 0.6)),
            "--simplify", "0.3",
            "--pre-simplify", f"{0.2 / scale:.6g}",
            "--min-area", f"{min_area:.3g}",
            "--min-glyph", str(cfg.get("min_glyph", 0.7)),
            "--outdir", outdir, "--out-name", base]
    if cfg.get("labels", True):
        argv.append("--labels")
    if not S.get("pack"):
        _log("$ " + " ".join(a if " " not in a else repr(a) for a in argv[1:]) + "\n")

    old_argv, old_out = sys.argv, sys.stdout
    sys.argv, sys.stdout = argv, _JsWriter()
    packed = None
    try:
        if S.get("pack"):
            packed = _build_packed(cfg, outdir, base, min_area)
        else:
            extrude_map.main()
    finally:
        sys.argv, sys.stdout = old_argv, old_out

    # verify, with the same checks verify_plate prints on the desktop. Its face_parts
    # unions the STL's float32 triangles, which needs overlay noding; under snap rounding
    # that left hairline splits along shared edges. Instead: group the face's triangles
    # by shared vertices (one group = one physical piece), then rebuild each group's
    # outline from its boundary edges (exact), falling back to a welded union.
    import trimesh

    def face_parts(mesh, z, tol=1e-4):
        v, f = mesh.vertices, mesh.faces
        sel = f[np.all(np.abs(v[f][:, :, 2] - z) < tol, axis=1)]
        lab = _vertex_labels(np.vstack([sel[:, [0, 1]], sel[:, [1, 2]]]), len(v))[sel[:, 0]]
        out = []
        for c in dict.fromkeys(lab.tolist()):      # groups in order of first appearance
            tris = sel[lab == c]
            xy = v[tris][:, :, :2]
            want = 0.5 * np.abs(np.cross(xy[:, 1] - xy[:, 0], xy[:, 2] - xy[:, 0])).sum()
            if want <= 0:
                continue
            e = np.sort(np.vstack([tris[:, [0, 1]], tris[:, [1, 2]], tris[:, [2, 0]]]), axis=1)
            uniq, cnt = np.unique(e, axis=0, return_counts=True)
            poly = shapely.build_area(shapely.multilinestrings(v[uniq[cnt == 1]][:, :, :2]))
            if abs(poly.area - want) > 0.01 * want:
                poly = shapely.union_all([Polygon(t) for t in xy if Polygon(t).area > 0], grid_size=1e-4)
            ps = _parts(poly)
            if len(ps) > 1:    # lobes that meet at a single vertex: still one piece
                ps = _parts(poly.buffer(1e-4, join_style=2))
            if ps:
                out.append(max(ps, key=lambda p: p.area))
        return sorted(out, key=lambda p: -p.area)

    # waist() erodes each tile and re-grows the lobes. Pyodide's GEOS 3.12 buffer can
    # throw "assigned depths do not match" on the near-collinear arcs an erosion leaves
    # (Hungary at 315mm: re-growing a 1077mm2 lobe at w=4.0), which is fatal here. A
    # 0.01mm simplify before each buffer removes them; waist is reported in 0.1mm steps,
    # so the answer doesn't change.
    # Same answers, fewer buffers: an erosion still in one piece has no second lobe, and
    # re-growing only adds area, so two parts already over LOBE settle it without growing.
    def waist(poly, max_w=6.0):
        poly = poly.simplify(0.01, preserve_topology=True)
        for w in np.arange(0.2, max_w + 0.01, 0.1):
            e = poly.buffer(-w / 2)
            if e.is_empty:
                return w
            parts = _parts(e)
            if len(parts) < 2:
                continue
            if sum(q.area > verify_plate.LOBE for q in parts) >= 2:
                return w
            lobes = sorted((q.simplify(0.01, preserve_topology=True).buffer(w / 2) for q in parts),
                           key=lambda p: -p.area)
            if lobes[1].area > verify_plate.LOBE:
                return w
        return max_w

    verify_plate.face_parts = face_parts
    verify_plate.waist = waist
    _log("\nverifying...\n")
    rows = []
    stl_dir = f"{outdir}/stl"
    meshes = []
    for fn in sorted(os.listdir(stl_dir)):
        m = trimesh.load(f"{stl_dir}/{fn}")
        g, ink = verify_plate.glyph_height(m)
        parts = verify_plate.face_parts(m, m.vertices[:, 2].max())
        rows.append({"tile": fn[:-4], "glyph": round(g, 2), "ink": round(ink, 1),
                     "waist": round(float(verify_plate.waist(parts[0])), 1),
                     "area": round(parts[0].area, 1),
                     "extra": [round(p.area, 1) for p in parts[1:]], "_parts": parts})
        meshes.append(fn)
    # "fit" means how the tiles mate as a puzzle: for a packed plate that is measured at
    # their true positions, and the spacing on the bed is a separate check
    pairs = verify_plate.fit_pairs(packed[0] if packed else {r["tile"]: unary_union(r["_parts"]) for r in rows})
    for r in rows:
        r.pop("_parts")
    plate = f"{outdir}/{base}_plate.3mf"
    verify_plate.render_back(plate, f"{outdir}/back_preview.png", (12, 12 * 0.75))

    zpath = f"{outdir}/{base}_stl.zip"
    with zipfile.ZipFile(zpath, "w", zipfile.ZIP_DEFLATED) as z:
        for fn in meshes:
            z.write(f"{stl_dir}/{fn}", f"{base}_stl/{fn}")
    report = {
        "tiles": rows,
        "faint": [r["tile"] for r in rows if 0 < r["glyph"] < verify_plate.FAINT],
        "pairs": len(pairs),
        "gap": [round(min(p[0] for p in pairs), 2), round(max(p[0] for p in pairs), 2)] if pairs else None,
        "overlaps": [f"{a}/{b}" for _, a, b, ov in pairs if ov > 1e-6],
        "files": {"plate": plate, "zip": zpath, "geojson": src,
                  "back": f"{outdir}/back_preview.png"},
        "stls": [f"{stl_dir}/{fn}" for fn in meshes],
        "min_area": min_area,
    }
    if packed:
        close = verify_plate.fit_pairs(packed[1])
        b = np.array([g.bounds for g in packed[1].values()])
        report.update({
            "packed": True, "pieces": packed[2],
            "bed_spacing": round(min(p[0] for p in close), 2) if close else None,
            "bed_overlaps": [f"{a}/{b_}" for _, a, b_, ov in close if ov > 1e-6],
            "bed_extent": [round(float(b[:, 0].min()), 1), round(float(b[:, 1].min()), 1),
                           round(float(b[:, 2].max()), 1), round(float(b[:, 3].max()), 1)],
        })
    _log(f"done: {len(rows)} tiles, {len(pairs)} neighbour pairs, overlaps: {report['overlaps'] or 'none'}\n")
    return json.dumps(report)
