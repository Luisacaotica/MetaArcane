"""Improve edge strain across combined poses without moving the skeleton."""

import json
from pathlib import Path
import numpy as np
from scipy.optimize import minimize
from scipy.spatial.transform import Rotation


def relax(p, F, bones, w):
    studies = json.loads(Path("rig_checks/studies.json").read_text())
    poses = []
    for *_, pose in studies:
        for frac in [0.5, 0.75, 0.9, 1]:
            transforms = {None: np.eye(4)}
            for name, (parent, center) in bones.items():
                m = np.eye(4)
                m[:3, :3] = Rotation.from_euler(
                    "XYZ", np.array(pose.get(name, [0] * 3)) * frac, degrees=True
                ).as_matrix()
                m[:3, 3] = center - m[:3, :3] @ center
                transforms[name] = transforms[parent] @ m
            poses.append([transforms[name][:3] for name in bones])
    matrices = np.array(poses)
    edges = np.unique(
        np.sort(np.vstack([F[:, [j - 1, j]] for j in range(3)]), axis=1), axis=0
    )
    ends = edges[
        (np.ptp(w[edges], axis=1).max(1) > 0.0001)
        & (np.linalg.norm(p[edges[:, 0]] - p[edges[:, 1]], axis=1) > 0.0999)
    ]
    verts, index = np.unique(ends, return_inverse=True)
    i, j = index.reshape(-1, 2).T
    x = p[verts]
    length = np.linalg.norm(x[i] - x[j], axis=1)
    ids = np.argsort(-w[verts], axis=1)[:, :4]
    weights = np.take_along_axis(w[verts], ids, axis=1)
    y = np.c_[x, np.ones(len(x))]
    posed = np.einsum("svkij,vj->svki", matrices[:, ids], y)
    base = (posed * weights[None, :, :, None]).sum(2)
    travel = posed[:, :, 1] - posed[:, :, 0]
    error = base[:, i] - base[:, j]
    ratio = np.linalg.norm(error, axis=2) / length
    focus = np.unique(index.reshape(-1, 2)[((ratio < 0.72) | (ratio > 1.76)).any(0)])
    near = np.isin(i, focus) | np.isin(j, focus)
    s, e = np.where(near[None] & ((ratio < 0.85) | (ratio > 1.54)))
    a, b = i[e], j[e]
    delta, da, db = error[s, e], travel[s, a], travel[s, b]

    def loss(q):
        v = delta + da * q[a, None] - db * q[b, None]
        size = np.linalg.norm(v, axis=1)
        r = size / length[e]
        err = r - np.clip(r, 0.542, 1.95)
        grad = v * (err / (size * length[e]))[:, None]
        g = np.bincount(a, weights=(grad * da).sum(1), minlength=len(q)) - np.bincount(
            b, weights=(grad * db).sum(1), minlength=len(q)
        )
        return 0.5 * (err @ err + 0.002 * (q @ q)), g + 0.002 * q

    bound = np.isin(np.arange(len(x)), focus) * (weights[:, 1] > 0) * 0.075
    result = minimize(
        loss,
        np.zeros(len(x)),
        jac=True,
        method="L-BFGS-B",
        bounds=list(zip(-np.minimum(weights[:, 1], bound), bound)),
        options={"maxiter": 400, "ftol": 1e-12},
    )
    w[verts, ids[:, 0]] -= result.x
    w[verts, ids[:, 1]] += result.x
    print("Pose strain loss", result.fun, flush=True)
