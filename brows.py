"""Angular brow ribbons attached to triangles of the reduced face."""

import cv2
import numpy as np
from mesh import rgb


def eyebrows(surface, p, rest, faces, lookup, targets):
    # Cross sections in neutral portrait coordinates, from root to tail.
    sections = np.array(
        [
            [0.85, 1.54, 1.91],
            [1.06, 1.48, 2.24],
            [1.23, 1.50, 2.06],
            [1.85, 1.61, 2.18],
            [2.7, 1.95, 2.49],
            [3.48, 2.26, 2.85],
            [4.12, 2.42, 3.03],
            [4.58, 2.36, 2.88],
            [5.04, 2.12, 2.54],
            [5.46, 1.84, 2.1],
            [5.82, 1.55, 1.61],
        ]
    )
    u, v = np.meshgrid(np.arange(len(sections)), [0, 0.23, 0.76, 1])
    x, lo, hi = sections[u].transpose(2, 0, 1)
    y = lo + (hi - lo) * v
    points = np.stack([np.r_[x.ravel(), -x.ravel()], np.tile(y.ravel(), 2)], 1)
    # Raycast in the original XY plane. Keep the nearest visible surface.
    triangles = rest[lookup[faces]]
    valid = (
        (triangles[:, :, 2].min(1) > 3)
        & (triangles[:, :, 1].max(1) > 1)
        & (triangles[:, :, 1].min(1) < 3.5)
    )
    a, b, c = triangles[valid].transpose(1, 0, 2)
    bx, by = (b - a)[:, :2].T
    cx, cy = (c - a)[:, :2].T
    dx, dy = (points[:, None, :] - a[:, :2]).transpose(2, 0, 1)
    det = bx * cy - by * cx
    det[abs(det) < 1e-10] = np.nan
    s = (dx * cy - dy * cx) / det
    t = (dy * bx - dx * by) / det
    bary = np.stack([1 - s - t, s, t], 2)
    depth = (bary * triangles[valid, :, 2]).sum(2)
    depth[~(bary >= -1e-6).all(2)] = -np.inf
    if not np.isfinite(depth.max(1)).all():
        raise ValueError("Brow anchor outside forehead")
    i = depth.argmax(1)
    anchors = faces[valid][i]
    weights = bary[np.arange(len(i)), i, :, None]

    def attach(data):
        return (weights * data[anchors]).sum(1)

    pos = attach(p[lookup])
    relief = np.array([0.035, 0.22, 0.19, 0.03])[:, None] * np.minimum(
        1, (hi - lo) / 0.55
    )
    # Keep the narrow tail clear of the curved temple between anchors.
    relief += 0.06 * np.clip((x - 4.8) / 0.75, 0, 1)
    pos[:, 2] += np.tile(relief.ravel(), 2)
    idx = np.arange(u.size).reshape(u.shape)
    a, b, c, d = [
        k.ravel() for k in (idx[:-1, :-1], idx[:-1, 1:], idx[1:, 1:], idx[1:, :-1])
    ]
    side = np.vstack([np.stack([a, b, c], 1), np.stack([a, c, d], 1)])
    f = np.vstack([side, side[:, ::-1] + u.size])
    uv = np.column_stack([u.ravel() / (len(sections) - 1), v.ravel()])
    img = np.full((32, 128, 3), 226, np.uint8)
    for j in range(0, 128, 9):
        cv2.line(
            img,
            (j, 31),
            (j + int(18 * np.sin(j / 34)), 0),
            (197, 193, 187),
            2,
            cv2.LINE_AA,
        )
    colors = np.tile(rgb("452535"), (len(pos), 1))
    mesh = surface(
        pos, colors, f, np.tile(uv, (2, 1)), cv2.imencode(".png", img)[1].tobytes()
    )
    mesh.targets = {k: attach(delta) for k, delta in targets.items()}
    return mesh
