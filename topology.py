from collections import defaultdict, Counter
import numpy as np


def loops(p, faces):
    edges = set()
    fans = defaultdict(dict)
    for q in faces:
        assert len(q) == len(set(q)) == 4
        for i, a in enumerate(q):
            b = q[(i + 1) % 4]
            assert (a, b) not in edges
            edges.add((a, b))
            fans[a][q[i - 1]] = b
    assert all((b, a) in edges for a, b in edges)
    print("valence", Counter(map(len, fans.values())))
    found = []
    while edges:
        a, b = next(iter(edges))
        chain = [a]
        while (a, b) in edges:
            edges.remove((a, b))
            edges.remove((b, a))
            chain.append(b)
            if len(fans[b]) != 4:
                break
            a, b = b, fans[b][fans[b][a]]
        if chain[0] == chain[-1] and len(set(chain)) == len(chain) - 1:
            v = p[chain]
            if v[:, 2].min() > 0.1:
                print(len(chain) - 1, v.min(0).round(2), v.max(0).round(2))
                found.append(chain)
    return found


def eye(p, faces, side):
    q = np.array(faces)
    x, y, z = p[q].mean(1).T
    best = 999
    for w in np.arange(0.105, 0.141, 0.005):
        for h in np.arange(0.055, 0.092, 0.004):
            mask = (((x * side - 0.16) / w) ** 2 + ((y - 0.01) / h) ** 2 < 1) & (
                z > 0.18
            )
            edges = {
                (a, b)
                for face in q[mask].tolist()
                for a, b in zip(face, face[1:] + face[:1])
            }
            border = [(a, b) for a, b in edges if (b, a) not in edges]
            nxt = dict(border)
            if len(nxt) != len(border):
                continue
            ids = [min(nxt)]
            for _ in range(len(nxt) - 1):
                ids.append(nxt[ids[-1]])
            if len(set(ids)) != len(ids):
                continue
            v = p[ids]
            score = np.linalg.norm(
                np.roll(v, 1, 0) + np.roll(v, -1, 0) - 2 * v, axis=1
            ).sum()
            if score < best:
                best = score
                choice = ids, mask
    ids, mask = choice
    # Duplicate the boundary on either side of a regular closed support loop.
    count = len(ids)
    inner = np.arange(len(p), len(p) + count)
    mid = inner + count
    v = p[ids]
    normal = np.zeros_like(p)
    for i in range(4):
        a, b, c = np.roll(q, i, axis=1)[:, :3].T
        np.add.at(normal, b, np.cross(p[c] - p[b], p[a] - p[b]))
    n = normal[ids]
    n /= np.linalg.norm(n, axis=1, keepdims=True)
    inward = np.cross(n, np.roll(v, -1, 0) - np.roll(v, 1, 0))
    inward /= np.linalg.norm(inward, axis=1, keepdims=True)
    v = 0.66 * v + 0.17 * (np.roll(v, 1, 0) + np.roll(v, -1, 0))
    rename = np.arange(len(p))
    rename[ids] = inner
    q[mask] = rename[q[mask]]
    p[ids] = v - 0.005 * inward
    p = np.vstack([p, v + 0.005 * inward, v])
    for a, b in [(ids, mid), (mid, inner)]:
        q = np.vstack([q, np.stack([a, np.roll(a, -1), np.roll(b, -1), b], 1)])
    return p, q.tolist()


def regions(p, faces):
    x, y, z = p[np.array(faces)].mean(1).T
    x = abs(x)
    color = np.full(len(x), 0x659BCE)

    def paint(mask, c):
        color[mask] = c

    paint((y < -0.10) & (z > 0.10) & (y > -0.39), 0xCE994E)
    paint((x > 0.298) & (abs(y + 0.05) < 0.15) & (z < 0.11) & (z > -0.145), 0xDD5776)
    paint((x < 0.082) & (y < 0.115) & (y > -0.13) & (z > 0.28), 0x9963BE)
    paint(
        (((x - 0.16) / 0.143) ** 2 + ((y - 0.008) / 0.132) ** 2 < 1) & (z > 0.15),
        0x47CDB3,
    )
    r = (x / 0.204) ** 2 + ((y + 0.244) / 0.17) ** 2
    paint((r < 1) & (z > 0.16), 0xD05798)
    paint((r < 0.74) & (z > 0.16), 0xD46B69)
    paint((x < 0.09) & (y > -0.24) & (y < -0.16) & (z > 0.32), 0x659BCE)
    paint((x < 0.078) & (y > -0.195) & (y < -0.111) & (z > 0.35), 0xF19B5D)
    paint(((x / 0.143) ** 2 + ((y + 0.267) / 0.068) ** 2 < 1) & (z > 0.29), 0xF1CC62)
    return color.tolist()


def relax_temples(p, faces):
    q = np.array(faces)
    a, b = q.ravel(), np.roll(q, -1, axis=1).ravel()
    x, y, z = p.T
    weight = 0.48 * np.clip((y - 0.085) / 0.08, 0, 1) * np.clip((z + 0.14) / 0.18, 0, 1)
    for _ in range(7):
        normals = np.zeros_like(p)
        delta = np.zeros_like(p)
        np.add.at(
            normals, a, np.cross(p[b] - p[a], p[np.roll(q, 1, axis=1).ravel()] - p[a])
        )
        normals /= np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-10)
        np.add.at(delta, a, p[b] - p[a])
        delta /= np.maximum(np.bincount(a, minlength=len(p))[:, None], 1)
        p += weight[:, None] * (
            delta - normals * (normals * delta).sum(1, keepdims=True)
        )
    u, v, w, t = p[q].transpose(1, 0, 2)
    assert ((np.cross(v - u, w - u) * np.cross(w - u, t - u)).sum(1) > 0).all()
