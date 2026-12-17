"""Compress per-corner Blender UVs into a stable render-to-cage lookup."""

import numpy as np

q = np.load("assets/master.npz")["q"]
uv = np.load("local/quad_uv.npy")
rows, index = np.unique(
    np.column_stack([q.ravel(), uv.reshape(-1, 2)]), axis=0, return_inverse=True
)
corners = index.reshape(-1, 4).astype("i")
coords = rows[:, 1:].astype("f")

# Match the geometry-based diagonal selection in cage.py.
p = np.load("assets/master.npz")["p"]


def score(f):
    a, b, c, d = p[f].transpose(1, 0, 2)
    n, m = np.cross(b - a, c - a), np.cross(c - a, d - a)
    return (n * m).sum(1) / (np.linalg.norm(n, axis=1) * np.linalg.norm(m, axis=1))


original = corners
corners = np.where(
    (score(np.roll(q, 1, axis=1)) > score(q))[:, None],
    np.roll(corners, 1, axis=1),
    corners,
)
# Constrain exported triangles. Minimize the total
# squared displacement of bad corners subject to their neighbors staying valid.
from scipy.optimize import minimize


def areas(v):
    return np.cross(np.roll(v, 1, axis=1) - v, np.roll(v, -1, axis=1) - v)[:, 1::2]


bad = (areas(coords[corners]) <= 0).any(1)
for row in corners[bad]:
    if (areas(coords[row[None]]) > 0).all():
        continue
    row = np.unique(corners[np.isin(corners, row).any(1)])
    faces = corners[np.isin(corners, row).any(1)]
    local, idx = np.unique(faces, return_inverse=True)
    ix = idx.reshape(-1, 4)
    ids = np.searchsorted(local, row)
    uv = (coords[local].astype(float) - coords[row[0]]) * 1e5

    def constraints(x):
        v = uv.copy()
        v[ids] += x.reshape(-1, 2)
        return areas(v[ix]).ravel() - 2.0

    res = minimize(
        lambda x: x @ x,
        np.zeros(len(row) * 2),
        method="SLSQP",
        options={"eps": 1e-4},
        constraints={"type": "ineq", "fun": constraints},
    )
    if not res.success:
        print(len(row), res.message, constraints(res.x).min())
    coords[row] += res.x.reshape(-1, 2) * 1e-5
assert (areas(coords[corners]) > 0).all()
np.savez_compressed(
    "assets/unwrap.npz", lookup=rows[:, 0].astype("i"), uv=coords, corners=original
)
