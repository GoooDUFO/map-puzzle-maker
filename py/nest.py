"""Pack map pieces onto a print bed at the largest shared scale.

Every piece keeps its true shape and relative size, so the printed tiles still mate as
one map; they are only translated and rotated (never mirrored, the engraving depends on
that) to use the blank space a geographic layout leaves.

Method: raster bottom-left-fill. Each piece is drawn onto a pixel grid, dilated so two
non-colliding masks guarantee `clearance` mm between the real outlines. An FFT correlation
against the occupied grid gives every collision-free position at once, which handles
concave pieces and holes for free. Largest pieces go first; a binary search on the scale
looks for the biggest one that fits, first on a coarse grid and then on a fine one.
"""
import math
import random
import time

import numpy as np
from PIL import Image, ImageDraw


class Piece:
    def __init__(self, poly, tol):
        s = poly.simplify(tol, preserve_topology=True)
        if s.is_empty or s.geom_type != "Polygon":
            s = poly
        c = s.centroid
        self.c = (c.x, c.y)
        self.rings = [np.asarray(r.coords)[:-1, :2] - self.c for r in (s.exterior, *s.interiors)]
        self.area = poly.area
        a = _long_axis(s)
        self.angles = _dedupe([a, a + 90, 0, 90])                   # coarse
        self.all_angles = _dedupe([a, a + 90, a + 180, a + 270, 0, 90, 180, 270])

    def extent(self, deg):
        xy = _rotate(self.rings[0], deg)
        return xy[:, 0].max() - xy[:, 0].min(), xy[:, 1].max() - xy[:, 1].min()


def _long_axis(poly):
    mrr = poly.minimum_rotated_rectangle
    if mrr.geom_type != "Polygon":
        return 0.0
    c = list(mrr.exterior.coords)
    best, ang = 0.0, 0.0
    for k in range(2):
        dx, dy = c[k + 1][0] - c[k][0], c[k + 1][1] - c[k][1]
        if math.hypot(dx, dy) > best:
            best, ang = math.hypot(dx, dy), math.degrees(math.atan2(dy, dx))
    return -ang       # rotating by this lays the long side along x


def _dedupe(angles):
    out = []
    for a in angles:
        a %= 360
        if all(min(abs(a - b), 360 - abs(a - b)) > 3 for b in out):
            out.append(a)
    return out


def _rotate(xy, deg):
    t = math.radians(deg)
    c, s = math.cos(t), math.sin(t)
    return np.column_stack((c * xy[:, 0] - s * xy[:, 1], s * xy[:, 0] + c * xy[:, 1]))


def _mask(piece, deg, scale, px, grow):
    """Boolean mask of the rotated piece, plus (off_x, off_y) in mm: the mm position of a
    piece-local point is local + off + anchor * px."""
    rings = [_rotate(r, deg) * scale for r in piece.rings]
    x0, y0 = rings[0].min(axis=0)
    x1, y1 = rings[0].max(axis=0)
    pad = grow + 1
    w, h = int((x1 - x0) / px) + 2 * pad + 2, int((y1 - y0) / px) + 2 * pad + 2
    img = Image.new("L", (w, h), 0)
    d = ImageDraw.Draw(img)
    pts = [[(p[0], p[1]) for p in (r - (x0, y0)) / px + pad] for r in rings]
    d.polygon(pts[0], fill=1)
    for hole in pts[1:]:
        d.polygon(hole, fill=0)
    for ring in pts:               # thick outline = dilation, with no geometry ops to fail
        d.line(ring + ring[:1], fill=1, width=2 * grow + 1, joint="curve")
    m = np.asarray(img, dtype=bool)
    ys, xs = np.nonzero(m.any(axis=1))[0], np.nonzero(m.any(axis=0))[0]
    oy, ox = ys[0], xs[0]
    m = m[oy:ys[-1] + 1, ox:xs[-1] + 1]
    return m, (pad - ox) * px - x0, (pad - oy) * px - y0


def _pack(pieces, order, W, H, px, scale, grow, axis, fine, cache):
    """One bottom-left-fill pass. Returns [(deg, tx, ty)] by piece index, or None."""
    occ = np.zeros((H, W), dtype=np.float64)
    placed = {}
    empty = True
    for i in order:
        p = pieces[i]
        F_occ = None if empty else np.fft.rfft2(occ)
        best = None
        for deg in (p.all_angles if fine else p.angles):
            key = (i, deg)
            if key not in cache:
                m, ox, oy = _mask(p, deg, scale, px, grow)
                if m.shape[0] > H or m.shape[1] > W:
                    cache[key] = None
                else:
                    cache[key] = (m, ox, oy, np.fft.rfft2(m.astype(np.float64), s=(H, W)))
            entry = cache[key]
            if entry is None:
                continue
            m, ox, oy, F_m = entry
            mh, mw = m.shape
            if empty:
                free = np.ones((H - mh + 1, W - mw + 1), dtype=bool)
            else:
                corr = np.fft.irfft2(F_occ * np.conj(F_m), s=(H, W))
                free = corr[:H - mh + 1, :W - mw + 1] < 0.5
            if axis == 0:     # lowest row, then leftmost
                rows = np.nonzero(free.any(axis=1))[0]
                if not len(rows):
                    continue
                ay = rows[0]
                ax = np.argmax(free[ay])
                score = (ay + mh, ax + mw)
            else:             # leftmost column, then lowest
                cols = np.nonzero(free.any(axis=0))[0]
                if not len(cols):
                    continue
                ax = cols[0]
                ay = np.argmax(free[:, ax])
                score = (ax + mw, ay + mh)
            if best is None or score < best[0]:
                best = (score, deg, ax, ay, m, ox, oy)
        if best is None:
            return None
        _, deg, ax, ay, m, ox, oy = best
        occ[ay:ay + m.shape[0], ax:ax + m.shape[1]] += m
        empty = False
        placed[i] = (deg, ox + ax * px, oy + ay * px)
    return placed


def _attempt(pieces, orders, bw, bh, scale, cells, clearance, fine, deadline):
    px = max(bw, bh) / cells
    W, H = int(bw / px), int(bh / px)
    # 0.75px makes the mask cover every pixel the outline touches, so disjoint masks mean
    # disjoint outlines; the rest of the dilation is half the clearance
    grow = int(math.ceil(clearance / 2 / px + 0.75))
    cache = {}
    for order in orders:
        for axis in (0, 1):
            if time.time() > deadline:
                return None
            res = _pack(pieces, order, W, H, px, scale, grow, axis, fine, cache)
            if res is not None:
                return res
    return None


def nest(polys, bed_w, bed_h, lo, clearance=0.6, budget=20.0, hint=None):
    """Largest scale at which `polys` (shapely Polygons, planar units) pack on a bed_w x
    bed_h mm bed. `lo` is a scale known to be worth beating (the map layout's); `hint` a
    previous answer, which narrows the search when only a piece or two has changed.

    Returns (scale, transforms) with one (deg, tx, ty) per poly, meaning: move the poly's
    centre `c` to the origin, rotate by deg, multiply by scale, add (tx, ty). Each entry
    of `centres` is that c. Returns (None, None, None) if nothing fits at or above lo.
    """
    deadline = time.time() + budget
    tol = 0.1 / max(lo, 1e-9)
    pieces = [Piece(p, tol) for p in polys]
    total = sum(p.area for p in pieces)

    # the most it could be: pieces can't cover more of the bed than exists, and the
    # biggest one must fit in its best rotation
    hi = math.sqrt(0.95 * bed_w * bed_h / total)
    for p in pieces:
        fit = 0.0
        for deg in p.all_angles:
            ew, eh = p.extent(deg)
            fit = max(fit, min(bed_w / max(ew, 1e-12), bed_h / max(eh, 1e-12)))
        hi = min(hi, fit)
    if hi <= lo:
        return None, None, None

    by_area = sorted(range(len(pieces)), key=lambda i: -pieces[i].area)
    by_long = sorted(range(len(pieces)), key=lambda i: -max(pieces[i].extent(pieces[i].angles[0])))
    orders = [by_area, by_long]
    n = len(pieces)
    coarse = 160 if n <= 80 else 220          # many pieces need finer cells to tell apart
    fine = 2 * coarse
    finest = 4 * coarse
    rng = random.Random(1)

    def shuffled():
        """Largest-first with some jitter: a different order often packs tighter."""
        return sorted(range(n), key=lambda i: -pieces[i].area * rng.uniform(0.55, 1.45))

    best = None
    a, b = lo, hi
    if hint and lo < hint < hi:
        a, b = max(lo, hint * 0.93), min(hi, hint * 1.07)

    def search(a, b, cells, is_fine, steps, stop, tries):
        nonlocal best
        for _ in range(steps):
            if time.time() > stop or b / a < 1.003:
                break
            mid = (a + b) / 2
            res = _attempt(pieces, tries, bed_w, bed_h, mid, cells, clearance, is_fine, stop)
            if res is not None:
                if best is None or mid > best[0]:
                    best = (mid, res)
                a = mid
            else:
                b = mid
        return a

    # coarse grid to find the range fast; finer grids waste less around each piece (a mask
    # is rounded up to whole cells), so they can then go higher. Keep trying new piece
    # orders on the finest grid for as long as the budget allows.
    a = search(a, b, coarse, False, 7, time.time() + budget * 0.25, orders)
    if best is None and a > lo:      # the hint range was all too big: widen it
        a = search(lo, a, coarse, False, 5, time.time() + budget * 0.2, orders)
    start = best[0] if best else lo
    search(start, min(hi, start * 1.25), fine, True, 5, time.time() + budget * 0.3, orders)
    start = best[0] if best else lo
    a = search(start, min(hi, start * 1.12), finest, True, 4, time.time() + budget * 0.25, orders)
    while best is not None and time.time() < deadline and best[0] < hi * 0.995:
        trial = min(hi, best[0] * 1.008)
        res = _attempt(pieces, [shuffled() for _ in range(2)], bed_w, bed_h, trial, finest, clearance, True, deadline)
        if res is not None:
            best = (trial, res)
    if best is None:
        return None, None, None
    scale, res = best
    return scale, [res[i] for i in range(n)], [p.c for p in pieces]
