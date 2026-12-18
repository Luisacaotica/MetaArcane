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
            [5.66, 1.68, 1.83],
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
    add_lashes(mesh, p, lookup, targets)
    return mesh


def add_lashes(mesh, p, lookup, targets):
    """Bind a tapered strip to each surviving upper lid loop, sharing the brow animation."""
    rims = np.array(
        [
            [
                2867,
                2866,
                2865,
                3822,
                2847,
                4120,
                3259,
                2918,
                2844,
                3237,
                2843,
                3196,
                2804,
            ],
            [631, 630, 629, 1616, 611, 1923, 1044, 682, 608, 1022, 607, 981, 568],
        ]
    )
    render = np.full(len(p), -1, int)
    render[lookup] = np.arange(len(lookup))
    anchors = render[rims]
    if (anchors < 0).any():
        raise ValueError("Missing upper eyelid anchor")

    # The wing extends past the outer corner, with the last lid vertex as its pivot.
    def follow(data):
        line = data[anchors]
        return np.concatenate([line, line[:, -1:]], axis=1)

    width = np.array(
        [
            0.012,
            0.038,
            0.071,
            0.115,
            0.152,
            0.187,
            0.204,
            0.224,
            0.258,
            0.285,
            0.298,
            0.282,
            0.235,
            0.012,
        ]
    )
    # Keep the graphic weight proportional to the edited aperture width.
    span = abs(p[rims[:, -1], 0] - p[rims[:, 0], 0]).mean()
    factor = np.clip(span / 3.69, 0.64, 1.05)
    width *= factor
    lift = np.array([0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0.01, 0.045, 0.14, 0.355])
    lift *= factor
    t = np.array([0, 0.5, 1])[:, None]
    strips = follow(p[lookup])[:, None, :, :] + np.zeros((2, len(t), len(width), 3))
    strips[:, :, :, 1] += lift + (t - 0.12) * width
    strips[:, :, :, 2] += 0.018 + width * (0.5 + 0.22 * np.sin(t * np.pi))
    strips[:, :, -1, 0] += factor * np.array([0.52, -0.52])[:, None]
    strips[:, :, -3:, 2] += np.array([0.12, 0.38, 0.23])
    strips[:, :, -2, 0] += np.array([0.065, -0.065])[:, None]
    strips[:, :, :3, 2] += 0.025
    grid = np.arange(len(t) * len(width)).reshape(len(t), -1)
    a, b, c, d = [
        k.ravel() for k in (grid[:-1, :-1], grid[:-1, 1:], grid[1:, 1:], grid[1:, :-1])
    ]
    faces = np.vstack([np.stack([a, b, c], 1), np.stack([a, c, d], 1)])
    mesh.f = np.vstack(
        [mesh.f, faces + len(mesh.p), faces[:, ::-1] + len(mesh.p) + grid.size]
    )
    pos = strips.reshape(-1, 3)
    mesh.p = np.vstack([mesh.p, pos])
    mesh.c = np.vstack([mesh.c, np.tile(rgb("321529"), (len(pos), 1))])
    uv = np.column_stack(
        [
            np.tile(np.linspace(0, 1, len(width)), len(t)),
            np.repeat(t.ravel(), len(width)),
        ]
    )
    mesh.uv = np.vstack([mesh.uv, uv, uv])
    for key, delta in targets.items():
        travel = np.repeat(follow(delta)[:, None, :, :], len(t), axis=1)
        mesh.targets[key] = np.vstack([mesh.targets[key], travel.reshape(-1, 3)])
