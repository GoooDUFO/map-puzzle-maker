"""Split a big map over several beds, keeping real positions.

Every bed prints at the same scale, so tiles from different files still mate. The planner
looks for the largest scale at which N bed-sized windows can cover the map with every
region whole inside one window. It works on bounding boxes, in planar units (projected
degrees), so it is fast enough to rerun on every click. webapp.py adds the part that needs
geometry: finding room for far-off regions (Alaska, Hawaii) on one of the beds.
"""
import numpy as np

EPS = 1e-9
NODES = 3000     # search limit per scale tried; three beds never get near it


def sizes(bw, bh):
    """The bed both ways round (a plate may be turned 90 degrees)."""
    return [(bw, bh)] if abs(bw - bh) < 1e-9 else [(bw, bh), (bh, bw)]


def union_box(boxes):
    return boxes[:, 0].min(), boxes[:, 1].min(), boxes[:, 2].max(), boxes[:, 3].max()


def fit(box, bw, bh):
    """Largest scale at which a box fits the bed, either way round."""
    w, h = max(box[2] - box[0], 1e-12), max(box[3] - box[1], 1e-12)
    return max(min(a / w, b / h) for a, b in sizes(bw, bh))


def cover(boxes, n, bw, bh, s):
    """Index arrays for at most n groups whose boxes each fit the bed at scale s, or None.

    If a few windows cover a box, one of them sits in a corner of it (always true up to
    three windows, nearly always beyond that). So: put a window in each corner of what is
    left, take every region it holds whole, and recurse on the rest."""
    wins = [(w / s * (1 + EPS), h / s * (1 + EPS)) for w, h in sizes(bw, bh)]
    failed, nodes = set(), [0]

    def rec(idx, k):
        x0, y0, x1, y1 = union_box(boxes[idx])
        if any(x1 - x0 <= w and y1 - y0 <= h for w, h in wins):
            return [idx]
        key = (idx.tobytes(), k)
        nodes[0] += 1
        if k == 1 or key in failed or nodes[0] > NODES:
            return None
        b, options = boxes[idx], {}
        for w, h in wins:
            for ax in (x0, x1 - w):
                for ay in (y0, y1 - h):
                    e = 1e-9 * (abs(ax) + abs(ay) + w + h)
                    m = ((b[:, 0] >= ax - e) & (b[:, 1] >= ay - e)
                         & (b[:, 2] <= ax + w + e) & (b[:, 3] <= ay + h + e))
                    if m.any():
                        options[m.tobytes()] = m
        for m in sorted(options.values(), key=lambda m: -m.sum()):
            rest = rec(idx[~m], k - 1)
            if rest is not None:
                return [idx[m], *rest]
        failed.add(key)
        return None

    return rec(np.arange(len(boxes)), n)


def best_cover(boxes, n, bw, bh):
    """(scale, groups) for the largest scale at which n beds cover the boxes."""
    groups = [np.arange(len(boxes))]
    a = fit(union_box(boxes), bw, bh)
    b = min(fit(x, bw, bh) for x in boxes)      # the biggest region has to fit whole
    if n < 2 or b <= a * 1.001:
        return a, groups
    trial = b
    for _ in range(18):
        got = cover(boxes, n, bw, bh, trial)
        if got is None:
            b = trial
        else:
            groups = got
            a = max(trial, min(fit(union_box(boxes[g]), bw, bh) for g in got))
        if b / a < 1.001:
            break
        trial = (a + b) / 2
    return a, groups


def _pieces_of(group, near):
    """Connected sets of a group's members under the neighbour lists, biggest first."""
    left, out = set(group), []
    while left:
        todo = [min(left)]
        seen = set(todo)
        while todo:
            for j in near[todo.pop()]:
                if j in left and j not in seen:
                    seen.add(j)
                    todo.append(j)
        left -= seen
        out.append(seen)
    return sorted(out, key=lambda c: (-len(c), min(c)))


def tidy(groups, boxes, areas, near, bw, bh, s):
    """Same scale, nicer files: regions cut off from the rest of their file join the one
    they border when it has room, then border regions move to the file they sit closest to,
    which keeps every file one compact chunk of the map."""
    groups = [set(int(i) for i in g) for g in groups]

    def fits(g):
        return fit(union_box(boxes[sorted(g)]), bw, bh) >= s * (1 - 1e-9)

    for _ in range(4):
        moved = False
        for a, ga in enumerate(groups):
            for c in _pieces_of(ga, near)[1:]:
                for b, gb in enumerate(groups):
                    if b != a and any(j in gb for i in c for j in near[i]) and fits(gb | c):
                        ga -= c
                        gb |= c
                        moved = True
                        break
        if not moved:
            break
    # then each border region goes to the file whose middle it is nearer to
    mid = np.column_stack((boxes[:, 0] + boxes[:, 2], boxes[:, 1] + boxes[:, 3])) / 2

    def centre(g):
        g = sorted(g)
        return np.average(mid[g], axis=0, weights=areas[g])

    for _ in range(200):
        best, mids = None, [centre(g) for g in groups]
        for a, ga in enumerate(groups):
            if len(ga) < 2:
                continue
            for i in sorted(ga):
                for b in sorted({b for b, gb in enumerate(groups) if b != a and any(j in gb for j in near[i])}):
                    # what the move takes off the files' total spread (area x distance^2)
                    wa, wb = areas[sorted(ga)].sum(), areas[sorted(groups[b])].sum()
                    gain = (wa / (wa - areas[i]) * ((mid[i] - mids[a]) ** 2).sum()
                            - wb / (wb + areas[i]) * ((mid[i] - mids[b]) ** 2).sum()) * areas[i]
                    if gain <= 1e-9 or (best is not None and gain <= best[0]):
                        continue
                    if (len(_pieces_of(ga - {i}, near)) <= len(_pieces_of(ga, near))
                            and fits(groups[b] | {i})):
                        best = (gain, a, b, i)
        if best is None:
            break
        _, a, b, i = best
        groups[a].discard(i)
        groups[b].add(i)
    return [np.array(sorted(g)) for g in groups if g]
