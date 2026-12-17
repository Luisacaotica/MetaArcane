"""Offline constrained weight tuning on the welded cage. Run python -m author.bind."""

import numpy as np
from scipy.optimize import minimize
from scipy.spatial.transform import Rotation
from cage import F, deform
from rig_checks.weights import rig

p, height = deform({})
bones, (ids, w) = rig(p, height, refine=False)
weights = np.zeros((len(p), len(bones)))
np.add.at(weights, (np.arange(len(p))[:, None], ids), w)
original = weights.copy()


def tune(name, axis, angles):
    names = list(bones)
    child = {name}
    for key, (parent, _) in bones.items():
        if parent in child:
            child.add(key)
    group = np.isin(names, list(child))
    t = weights[:, group].sum(1)
    faces = F[np.ptp(t[F], axis=1) > 1e-6]
    verts, inv = np.unique(faces, return_inverse=True)
    a, b, c = inv.reshape(-1, 3).T
    pivot = np.array(bones[name][1])
    x = p[verts] - pivot
    u = t[verts]
    R = Rotation.from_euler(axis, angles, degrees=True).as_matrix()
    delta = x @ (R - np.eye(3)).transpose(0, 2, 1)
    edges = np.unique(
        np.sort(
            np.vstack([[a, b], [b, c], [c, a]])
            .reshape(3, 2, -1)
            .transpose(0, 2, 1)
            .reshape(-1, 2),
            axis=1,
        ),
        axis=0,
    )
    i, j = edges.T
    norm = lambda v: np.linalg.norm(v, axis=-1)
    base = norm(np.cross(x[b] - x[a], x[c] - x[a]))
    length = norm(x[i] - x[j])

    def loss(q):
        y = x + delta * q[:, None]
        A, B, C = y[:, a], y[:, b], y[:, c]
        n = np.cross(B - A, C - A)
        area = norm(n)
        r = area / base
        e = r - np.clip(r, 0.33, 2.65)
        # Protect ordinary ranges of motion more strongly than deep flexion.
        priority = np.where(np.trace(R, axis1=1, axis2=2) > 0.8, 28.0, 1.0)[:, None]
        normal = n * (priority * e / (base * np.maximum(area, 1e-10)))[:, :, None]

        def gradient(k, g):
            return np.bincount(
                k, weights=(g * delta[:, k]).sum((0, 2)), minlength=len(q)
            )

        grad = (
            gradient(a, np.cross(B - C, normal))
            + gradient(b, np.cross(C - A, normal))
            + gradient(c, np.cross(A - B, normal))
        )
        vec = y[:, i] - y[:, j]
        size = norm(vec)
        r = size / length
        stretch = r - np.clip(r, 0.59, 1.9)
        g = vec * (stretch / (length * np.maximum(size, 1e-10)))[:, :, None]
        grad += gradient(i, g) - gradient(j, g)
        penalty = 0.05
        return 0.5 * (
            (priority * e * e).sum()
            + (stretch * stretch).sum()
            + penalty * ((q - u) ** 2).sum()
        ), grad + penalty * (q - u)

    bounds = [
        (max(0, v - 0.18), min(1, v + 0.18)) if 1e-5 < v < 0.99999 else (v, v)
        for v in u
    ]
    res = minimize(
        loss, u, jac=True, method="L-BFGS-B", bounds=bounds, options={"maxiter": 180}
    )
    print(name, res.fun, res.nit, flush=True)
    for mask, old, new in [(group, u, res.x), (~group, 1 - u, 1 - res.x)]:
        weights[np.ix_(verts, mask)] *= np.divide(
            new, old, out=np.ones_like(old), where=old > 1e-8
        )[:, None]


for side, s in [("L", 1), ("R", -1)]:
    tune("UpperArm" + side, "z", s * np.array([-40, 55, 80, 95, 110, 118, 123]))
    tune(
        "Thigh" + side,
        "XYZ",
        [
            [28, 0, 0],
            *[[x, 0, 0] for x in range(-10, -56, -5)],
            [-65, 0, 0],
            [-75, 0, 0],
            [-90, 0, 10 * s],
            [-100, 10 * s, 15 * s],
            [-110, 17 * s, 20 * s],
        ],
    )
    tune("Shin" + side, "x", [45, 70, 90, 95, 103, 118, 124, 132])
from author.strain import relax

relax(p, F, bones, weights)
row, col = np.where(abs(weights - original) > 1e-10)
np.savez_compressed("assets/bind.npz", row=row, col=col, values=weights[row, col])
