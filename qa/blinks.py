"""Measure visible eyeball pixels under the lids on the actual reduced cage."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
from cage import COMP, REST, F, LOOKUP, TF, deform, expressions


def visible(p, side):
    # Orthographic z buffer, 0.2 mm samples. Select only the facial region.
    x, y, z = p.T
    valid = (abs(x * side - 3.3) < 3.6) & (abs(y) < 2.7) & (z > 4)
    take = valid[TF].all(1)
    f = TF[take]
    eye = COMP[LOOKUP[f[:, 0]]] >= 34
    v = p[f] * [50 * side, 50, 1] + [-40, 75, 0]
    low = np.ceil(v[:, :, :2].min(1)).astype(int).clip([0, 0], [250, 150])
    high = np.floor(v[:, :, :2].max(1)).astype(int).clip([-1, -1], [249, 149])
    wh = np.maximum(high - low + 1, 0)
    n = wh.prod(1)
    i = np.repeat(np.arange(len(f)), n)
    k = np.arange(len(i)) - (n.cumsum() - n)[i]
    x = low[i, 0] + k % wh[i, 0]
    y = low[i, 1] + k // wh[i, 0]
    a, b, c = v.transpose(1, 0, 2)
    bx, by, _ = (b - a).T
    cx, cy, _ = (c - a).T
    dx, dy = x - a[i, 0], y - a[i, 1]
    det = (bx * cy - by * cx)[i]
    with np.errstate(invalid="ignore", divide="ignore"):
        s = (dx * cy[i] - dy * cx[i]) / det
        t = (dy * bx[i] - dx * by[i]) / det
        inside = (s >= 0) & (t >= 0) & (s + t <= 1)
    depth = np.zeros((2, 150, 250))
    j = i[inside]
    np.maximum.at(
        depth,
        (eye[j].astype(int), y[inside], x[inside]),
        a[j, 2] + s[inside] * (b - a)[j, 2] + t[inside] * (c - a)[j, 2],
    )
    return int((depth[1] > depth[0]).sum())


if __name__ == "__main__":
    failures = []
    from itertools import product

    for style, size, opening in product((0, 95), (0, 50, 100), (0, 50, 100)):
        cfg = {"Stylize": style, "Eye size": size, "Openness": opening}
        if "--fit" in sys.argv:
            cfg["Surface fit"] = 100
        p, h = deform(cfg)
        targets = expressions(cfg, p)
        rest = p[LOOKUP] - [0, h, 0]
        for sign, name in [(1, "Left"), (-1, "Right")]:
            delta = targets["eyeBlink" + name]
            pixels = [visible(rest + w * delta, sign) for w in (0, 0.5, 1)]
            print(style, size, opening, name, pixels)
            if not pixels[0] > pixels[1] > pixels[2] or pixels[2] > 0:
                failures.append((style, size, opening, name))
    if failures:
        raise SystemExit(str(failures))
