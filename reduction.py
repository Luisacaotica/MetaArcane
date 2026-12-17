"""Reduce the fixed head by removing complete strips of quads."""

import numpy as np


def _rings(quads):
    start = quads.ravel().astype(np.int64)
    end = np.roll(quads, -1, axis=1).ravel().astype(np.int64)
    n = start.max() + 1
    twin = np.empty(len(start), dtype=np.int64)
    twin[np.argsort(start * n + end)] = np.argsort(end * n + start)
    if not np.array_equal(start[twin], end):
        raise ValueError("Expected a closed oriented shell")
    seen = np.zeros(len(start), bool)
    for i in range(len(start)):
        if seen[i]:
            continue
        ring = []
        while not seen[i]:
            ring.append(i)
            seen[i] = seen[twin[i]] = True
            i = twin[i ^ 2]
        ids = np.array(ring)
        if i == ring[0] and len(np.unique(ids // 4)) == len(ids):
            yield ids, twin[ids]


def _collapse(q, corners, ids, twin):
    # Both chart sides of a split vertex must collapse to matching UV copies.
    a, b = q.ravel()[ids], q.ravel()[twin]
    if np.unique(np.r_[a, b]).size != 2 * len(ids):
        raise ValueError("Self-intersecting strip")

    def after(e):
        return e // 4 * 4 + (e + 1) % 4

    src = corners.ravel()[np.r_[ids, after(twin)]]
    dst = corners.ravel()[np.r_[after(ids), twin]]
    vertex = np.arange(q.max() + 1, dtype=q.dtype)
    texel = np.arange(corners.max() + 1, dtype=corners.dtype)
    vertex[a] = b
    texel[src] = dst
    if not np.array_equal(texel[src], dst):
        raise ValueError("Strip crosses an incompatible UV seam")
    retain = np.ones(len(q), bool)
    retain[ids // 4] = False
    return retain, vertex[q[retain]], texel[corners[retain]]


# Directed half-edge seeds (4 * original quad + corner) on master.npz.
# Prefer broad continuous loops over dense eyelid and lip contact loops.
_SEEDS = (732, 705, 145, 181, 2161, 4449, 65, 9, 8182, 273, 12, 21804, 26484, 965, 431)


def reduce_head(quads, corners, rest, uv, shell):
    """Return retained face indices, welded quads and their UV corner ids.

    The strip selection is fixed across expressions and body slider settings.
    Each vertex collapses onto an existing neighbour, so the same indices also
    select rig weights and all morph targets without interpolation.
    """
    q = quads[:shell]
    c = corners[:shell]
    keep = np.arange(shell)
    rings = {}
    for ids, twin in _rings(q):
        rings[ids[0]] = ids
        rings[twin[0]] = twin[::-1]
    for seed in _SEEDS:
        # Earlier strips can cross this one. Walk only its surviving faces.
        ids = rings[seed]
        row = np.full(shell, -1)
        row[keep] = np.arange(len(keep))
        ids = row[ids // 4] * 4 + ids % 4
        ids = ids[ids >= 0]
        opposite = np.roll(ids, 1) ^ 2
        k, q, c = _collapse(q, c, ids, opposite)
        keep = keep[k]

    lookup = np.empty(len(uv), dtype=quads.dtype)
    lookup[corners] = quads
    if not np.array_equal(lookup[c], q):
        raise ValueError("Reduced UV corners no longer match their welded vertices")

    # Check both possible diagonals on every modified quad.
    changed = (q != quads[keep]).any(axis=1)
    a, b, d, e = rest[quads[keep[changed]]].transpose(1, 0, 2)
    original = np.cross(d - a, e - b)
    for i in range(4):
        a, b, d = rest[np.roll(q[changed], i, axis=1)[:, :3]].transpose(1, 0, 2)
        if np.any((np.cross(b - a, d - a) * original).sum(axis=1) <= 0):
            raise ValueError("Folded rest quad")
        a, b, d = uv[np.roll(c[changed], i, axis=1)[:, :3]].transpose(1, 0, 2)
        u, v = (b - a).T
        x, y = (d - a).T
        if np.any(u * y - v * x >= 0):
            raise ValueError("Folded atlas quad")

    return (
        np.r_[keep, np.arange(shell, len(quads))],
        np.vstack((q, quads[shell:])),
        np.vstack((c, corners[shell:])),
    )
