"""Pack map pieces onto a print bed at the largest shared scale.

Every piece keeps its true shape and relative size, so the printed tiles still mate as
one map; they are only translated and rotated (never mirrored, the engraving depends on
that) to use the blank space a geographic layout leaves.

Method: raster bottom-left-fill. Each piece is drawn onto a pixel grid, dilated so two
non-colliding masks guarantee `clearance` mm between the real outlines. An FFT correlation
against the occupied grid gives every collision-free position at once, which handles
concave pieces and holes for free. Largest pieces go first; a binary search on the scale
looks for the biggest one that fits, first on a coarse grid and then on finer ones, and
then shuffled piece orders keep nudging it up.

The search is a generator (Nester.run), so the page can run it in short slices: it shows
the best packing so far, keeps improving it between slices, and a click in the meantime
waits a fraction of a second instead of a whole search.
"""
import math
import random
import time

import numpy as np
import shapely
import shapely.affinity
from PIL import Image, ImageDraw


class Piece:
    def __init__(self, poly, tol):
        s = poly.simplify(tol, preserve_topology=True)
        if s.is_empty or s.geom_type != "Polygon":
            s = poly
        # the centre comes from the exact outline, so every search over the same part
        # agrees on it and their transforms can be swapped (see Nester's `start`)
        c = poly.centroid
        self.c = (c.x, c.y)
        self.poly = shapely.affinity.translate(s, -c.x, -c.y)
        self.area = poly.area
        self._simple = {}
        a = _long_axis(s)
        self.angles = _dedupe([a, a + 90, 0, 90])                   # coarse
        self.all_angles = _dedupe([a, a + 90, a + 180, a + 270, 0, 90, 180, 270])
        self.ext = {d: self._extent(d) for d in self.all_angles}

    def rings(self, tol):
        """Outline rings, centred, simplified by `tol` (piece units). Drawing cost grows with
        the vertex count, and a coarse grid can't show detail finer than a cell anyway."""
        key = round(math.log(max(tol, 1e-12)) * 8)       # ~13% buckets
        if key not in self._simple:
            s = self.poly.simplify(tol, preserve_topology=True)
            if s.is_empty or s.geom_type != "Polygon":
                s = self.poly
            self._simple[key] = [np.asarray(r.coords)[:-1, :2] for r in (s.exterior, *s.interiors)]
        return self._simple[key]

    def best_angle(self, bw, bh):
        """(scale, angle) at which the piece alone fits the bed biggest, to 5 degrees."""
        def fit(d):
            w, h = self._extent(d)
            return min(bw / max(w, 1e-12), bh / max(h, 1e-12))
        return max((fit(d), -d) for d in range(0, 180, 5))

    def add_best_angle(self, bw, bh, hi):
        """Also try the angle that fits it biggest, when its usual ones fall short of `hi`."""
        now = max(min(bw / max(w, 1e-12), bh / max(h, 1e-12)) for w, h in self.ext.values())
        if now >= hi:
            return
        s, neg = self.best_angle(bw, bh)
        if s > now * 1.01:
            d = float(-neg)
            self.angles = self.angles + [d]
            self.all_angles = self.all_angles + [d, d + 180]
            self.ext.update({a: self._extent(a) for a in (d, d + 180)})

    def _extent(self, deg):
        xy = _rotate(np.asarray(self.poly.exterior.coords), deg)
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


SIMPLIFY_PX = 0.15     # outline simplification while drawing, in cells; added to the dilation


def _grow(clearance, px):
    # 0.75px makes the mask cover every pixel the outline touches, so disjoint masks mean
    # disjoint outlines; the rest of the dilation is half the clearance, plus what the
    # drawing simplification may have moved the outline
    return int(math.ceil(clearance / 2 / px + 0.75 + SIMPLIFY_PX))


def _mask(piece, deg, scale, px, grow):
    """Boolean mask of the rotated piece, plus (off_x, off_y) in mm: the mm position of a
    piece-local point is local + off + anchor * px."""
    rings = [_rotate(r, deg) * scale for r in piece.rings(SIMPLIFY_PX * px / scale)]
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


class Grid:
    """One bed raster at one scale: cell size, dilation and the masks drawn at it."""

    def __init__(self, bw, bh, cells, scale, clearance):
        self.px = max(bw, bh) / cells
        self.W, self.H = int(bw / self.px), int(bh / self.px)
        self.scale = scale
        self.grow = _grow(clearance, self.px)
        self.cache = {}
        # rows of the 2-D DFT shift: placing at (ay, ax) multiplies a mask's spectrum by
        # ey[ay] (outer) ex[ax]
        self.ky = np.arange(self.H)
        self.kx = np.arange(self.W // 2 + 1)

    def entry(self, pieces, i, deg):
        key = (i, deg)
        if key not in self.cache:
            m, ox, oy = _mask(pieces[i], deg, self.scale, self.px, self.grow)
            if m.shape[0] > self.H or m.shape[1] > self.W:
                self.cache[key] = None
            else:
                self.cache[key] = (m, ox, oy, np.fft.rfft2(m.astype(np.float64), s=(self.H, self.W)))
        return self.cache[key]

    def add(self, F_occ, F_m, ax, ay):
        """Occupancy spectrum with a mask added at cell (ax, ay): a shift of the mask's
        spectrum, exact for a placement that doesn't wrap (none do), and no forward FFT."""
        shift = np.exp(-2j * np.pi * self.ky * ay / self.H)[:, None] * np.exp(-2j * np.pi * self.kx * ax / self.W)[None, :]
        return F_m * shift if F_occ is None else F_occ + F_m * shift

    def place(self, pieces, F_occ, i, angles, axis):
        """Best free spot for piece i, as (score, deg, ax, ay, ox, oy, F_m), or None."""
        H, W = self.H, self.W
        best = None
        for deg in angles:
            entry = self.entry(pieces, i, deg)
            if entry is None:
                continue
            m, ox, oy, F_m = entry
            mh, mw = m.shape
            if F_occ is None:
                ay = ax = 0
                score = (mh, mw) if axis == 0 else (mw, mh)
            else:
                corr = np.fft.irfft2(F_occ * np.conj(F_m), s=(H, W))
                free = corr[:H - mh + 1, :W - mw + 1] < 0.5
                if axis == 0:     # lowest row, then leftmost
                    rows = np.flatnonzero(free.any(axis=1))
                    if not len(rows):
                        continue
                    ay = rows[0]
                    ax = int(np.argmax(free[ay]))
                    score = (ay + mh, ax + mw)
                else:             # leftmost column, then lowest
                    cols = np.flatnonzero(free.any(axis=0))
                    if not len(cols):
                        continue
                    ax = cols[0]
                    ay = int(np.argmax(free[:, ax]))
                    score = (ax + mw, ay + mh)
            if best is None or score < best[0]:
                best = (score, deg, ax, ay, ox, oy, F_m)
        return best

    def _first_bed(self, pieces, occ, i, angles, axis):
        """Put piece i on the first bed with room for it (largest pieces come first, so this
        is first-fit decreasing). Its transform (deg, tx, ty, bed), or None."""
        for b, F_occ in enumerate(occ):
            best = self.place(pieces, F_occ, i, angles, axis)
            if best is not None:
                _, deg, ax, ay, ox, oy, F_m = best
                occ[b] = self.add(F_occ, F_m, ax, ay)
                return deg, ox + ax * self.px, oy + ay * self.px, b
            if F_occ is None:      # too big for an empty bed: the others won't help
                return None
        return None

    def pack(self, pieces, order, axis, fine, beds=1):
        """One bottom-left-fill pass. Returns {piece index: (deg, tx, ty, bed)}, or None."""
        occ = [None] * beds
        placed = {}
        for i in order:
            p = pieces[i]
            t = self._first_bed(pieces, occ, i, p.all_angles if fine else p.angles, axis)
            if t is None:
                return None
            placed[i] = t
        return placed

    def extend(self, pieces, known, beds=1):
        """Rebuild a packing found on this grid (transforms, None for pieces it lacks) and
        add the missing pieces in the free space, largest first. The full list of
        transforms, or None if one doesn't fit."""
        occ = [None] * beds
        out = list(known)
        for i, t in enumerate(known):
            if t is None:
                continue
            deg, tx, ty, b = t
            entry = self.entry(pieces, i, deg)
            if entry is None:
                return None
            _, ox, oy, F_m = entry
            occ[b] = self.add(occ[b], F_m, int(round((tx - ox) / self.px)), int(round((ty - oy) / self.px)))
        for i in sorted((i for i, t in enumerate(known) if t is None), key=lambda i: -pieces[i].area):
            out[i] = self._first_bed(pieces, occ, i, pieces[i].all_angles, 0)
            if out[i] is None:
                return None
        return out


class Nester:
    """Largest scale at which `polys` (shapely Polygons, planar units) pack on `beds` beds
    of bed_w x bed_h mm, all at that one scale. `lo` is a scale known to be worth beating (the map layout's).

    `start` is an optional packing (scale, transforms, cells) from another search over
    the same parts (same `tol`): e.g. the previous one with a removed piece taken out,
    which is still valid. A None transform marks a piece it lacks (an island the bigger
    scale now lets in, or a piece put back): those are fitted into its free space on the
    same grid. If that works it is the answer from the first moment and the search only
    looks above it; if not, the search starts from scratch.

    `tol` simplifies the outlines the masks are drawn from (planar units); keep it the
    same for every search over one map so their packings can be swapped.

    best = (scale, transforms, cells) with one (deg, tx, ty, bed) per poly, meaning: move the
    poly's centre `c` (see `centres`) to the origin, rotate by deg, multiply by scale, add
    (tx, ty). cells is the grid it was found on."""

    def __init__(self, polys, bed_w, bed_h, lo, clearance=0.6, start=None, seed=1, limit=None, tol=None,
                 beds=1):
        self.bw, self.bh, self.lo, self.clearance = bed_w, bed_h, lo, clearance
        self.beds = beds
        if tol is None:
            tol = 0.1 / max(lo, 1e-9)
        self.pieces = [Piece(p, tol) for p in polys]
        self.centres = [p.c for p in self.pieces]
        self.n = len(self.pieces)
        total = sum(p.area for p in self.pieces)

        # the most it could be: pieces can't cover more of the bed than exists, and the
        # biggest one must fit in its best rotation
        self.area_hi = math.sqrt(0.95 * beds * bed_w * bed_h / total)
        self.hi = hi = self._ceiling()
        if beds > 1 and hi <= lo * 1.001:
            hi = self._turn_big_pieces()
        self.best = None
        self.extended = 0
        if start is not None and start[0] >= lo:
            scale, known, cells = start
            if any(t is None for t in known):
                full = Grid(bed_w, bed_h, cells, scale, clearance).extend(self.pieces, known, beds)
                self.extended = sum(t is None for t in known) if full is not None else 0
            else:
                full = list(known)
            if full is not None:
                self.best = (scale, full, cells)
        self.rng = random.Random(seed)
        self.done = hi <= max(lo, self.best[0] if self.best else 0) * 1.001
        self.attempts = 0
        self.improved = False
        self.spent, self.limit = 0.0, limit
        self._gen = self.run()

    def _ceiling(self):
        return min(self.area_hi, *(max(min(self.bw / max(w, 1e-12), self.bh / max(h, 1e-12))
                                       for w, h in p.ext.values()) for p in self.pieces))

    def _turn_big_pieces(self):
        """With several beds there's often room to spare and one big piece (Xinjiang) sets
        the size. Give the pieces that do a slanted angle that fits them bigger."""
        for p in self.pieces:
            p.add_best_angle(self.bw, self.bh, self.area_hi)
        self.hi = self._ceiling()
        return self.hi

    # ------------------------------------------------------------------ search

    def _attempt(self, orders, scale, cells, fine):
        grid = Grid(self.bw, self.bh, cells, scale, self.clearance)
        for order in orders:
            for axis in (0, 1):
                self.attempts += 1
                res = grid.pack(self.pieces, order, axis, fine, self.beds)
                yield res
                if res is not None:
                    return

    def _try(self, orders, scale, cells, fine):
        """Generator: yields after every pass; ends with self._ok set."""
        self._ok = None
        for res in self._attempt(orders, scale, cells, fine):
            if res is not None:
                self._ok = res
            yield
        if self._ok is not None and (self.best is None or scale > self.best[0]):
            self.best = (scale, [self._ok[i] for i in range(self.n)], cells)
            self.improved = True

    def _search(self, a, b, cells, fine, steps, orders):
        for _ in range(steps):
            if b / a < 1.003:
                break
            mid = (a + b) / 2
            yield from self._try(orders, mid, cells, fine)
            if self._ok is not None:
                a = mid
            else:
                b = mid

    def _shuffled(self):
        """Largest-first with some jitter: a different order often packs tighter."""
        return sorted(range(self.n), key=lambda i: -self.pieces[i].area * self.rng.uniform(0.55, 1.45))

    def run(self):
        pieces, n, lo, hi = self.pieces, self.n, self.lo, self.hi
        if self.done:
            return
        by_area = sorted(range(n), key=lambda i: -pieces[i].area)
        by_long = sorted(range(n), key=lambda i: -max(pieces[i].ext[pieces[i].angles[0]]))
        orders = [by_area, by_long]
        coarse = 160 if n <= 80 else 220          # many pieces need finer cells to tell apart
        fine = 2 * coarse
        finest = 4 * coarse

        if self.best is not None:
            # resuming from a known packing (found on the finest grid): coarser grids
            # can't beat it, so look just above it on the finest one
            if self.beds > 1:
                # several beds: islands join early, while the search they interrupt is
                # still far from done, so look well above it too
                start = self.best[0]
                yield from self._search(start, min(hi, start * 1.35), fine, True, 5, orders)
            start = self.best[0]
            yield from self._search(start, min(hi, start * 1.08), finest, True, 3, orders)
        else:
            # the coarse grid wastes most around each piece (a mask rounds up to whole
            # cells); with many small pieces it may not even fit the map scale, and then
            # its whole search is wasted: check once and go straight to the fine grid
            yield from self._try(orders, lo * 1.001, coarse, False)
            if self._ok is not None:
                yield from self._search(lo * 1.001, hi, coarse, False, 6, orders)
            start = self.best[0] if self.best else lo
            yield from self._search(start, min(hi, start * 1.25), fine, True, 5, orders)
            start = self.best[0] if self.best else lo
            yield from self._search(start, min(hi, start * 1.12), finest, True, 4, orders)
        if self.best is None:
            return

        yield from self._nudge(finest)
        if self.beds > 1 and self.best[0] >= hi * 0.97 and self._turn_big_pieces() > hi * 1.01:
            start = self.best[0]
            yield from self._search(start, min(self.hi, start * 1.25), fine, True, 5, orders)
            yield from self._nudge(finest)

    def _nudge(self, finest):
        """Keep nudging the scale up with new piece orders; halve the step after a run of
        misses, and call it converged once even small steps keep missing."""
        hi = self.hi
        step, misses = 1.008, 0
        while self.best[0] < hi * 0.995:
            trial = min(hi, self.best[0] * step)
            yield from self._try([self._shuffled() for _ in range(2)], trial, finest, True)
            if self._ok is not None:
                misses = 0
                continue
            misses += 1
            if misses >= 10:
                if step <= 1.002:
                    break
                step, misses = 1 + (step - 1) / 2, 0

    def step(self, seconds):
        """Run the search for about `seconds`. True if the best packing got bigger."""
        self.improved = False
        t0 = time.time()
        if self.limit is not None:
            seconds = min(seconds, self.limit - self.spent)
        end = t0 + seconds
        while not self.done and time.time() < end:
            try:
                next(self._gen)
            except StopIteration:
                self.done = True
        self.spent += time.time() - t0
        if self.limit is not None and self.spent >= self.limit:
            self.done = True
        return self.improved


def nest(polys, bed_w, bed_h, lo, clearance=0.6, budget=20.0, hint=None):
    """One-shot form: search for `budget` seconds. Returns (scale, transforms, centres), or
    (None, None, None) if nothing fits at or above lo."""
    nr = Nester(polys, bed_w, bed_h, lo, clearance)
    nr.step(budget)
    if nr.best is None:
        return None, None, None
    return nr.best[0], nr.best[1], nr.centres
