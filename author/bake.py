import numpy as np


def read(name):
    p = []
    f = []
    uv = []
    for l in open("local/" + name):
        if l.startswith("v "):
            p.append(list(map(float, l.split()[1:4])))
        if l.startswith("vt "):
            uv.append(list(map(float, l.split()[1:3])))
        if l.startswith("f "):
            f.append([list(map(int, k.split("/")[:2])) for k in l.split()[1:]])
        if name == "body" and len(f) == 13378:
            break
    return np.array(p), f, np.array(uv)


def edges(f):
    e = np.vstack([np.column_stack([f[:, i], f[:, (i + 1) % 4]]) for i in range(4)])
    _, ii, n = np.unique(
        np.sort(e, axis=1), axis=0, return_counts=True, return_index=True
    )
    return e[ii[n == 1]]


H, hf, hu = read("head")
B, bf, bu = read("body")
h = np.array(hf[:14034])[:, :, 0] - 1
b = np.array(bf)[:, :, 0] - 1

import hashlib
from pathlib import Path

from scipy.sparse import coo_matrix

assert (
    hashlib.sha256(Path("local/head").read_bytes()).hexdigest()
    == "eedbc2576d8e5ea57f55255b8f98263213a1efb5431d8bfceed1d7aef10271f9"
)
assert (
    hashlib.sha256(Path("local/body").read_bytes()).hexdigest()
    == "8e761e6624b8f54536409135d1636da63b32486a90d4897f84e121d144f6fb4c"
)


def ring(f):
    d = dict(edges(f))
    start = next(iter(d))
    r = [start]
    while d[r[-1]] != start:
        r.append(d[r[-1]])
    assert len(r) == len(d)
    return np.array(r)


# Keep original head vertex IDs as the deformation transfer index.
head = H.copy()
head[:, 1] -= 3.61
head[:, 2] -= 1.1
body = B * 10
body[:, 1] -= 78
body[:, 2] -= 3.75
hi = h[H[h, 1].mean(1) > -9.6]
bi = b[B[b, 1].mean(1) < 6.025]
a = ring(hi)
c = ring(bi)[::-1]
a = np.roll(a, -np.argmax(H[a, 2]))
c = np.roll(c, -np.argmax(B[c, 2]))
assert len(a) == 80 and len(c) == 48
q = hi.tolist()
off = len(H)
q.extend((bi + off).tolist())
bridge = []
# Each sector reduces five upper edges to three lower edges.
for i in range(16):
    A = a[(5 * i + np.arange(6)) % 80]
    C = c[(3 * i + np.arange(4)) % 48] + off
    bridge.extend(
        [
            [C[0], C[1], A[1], A[0]],
            [C[1], A[3], A[2], A[1]],
            [C[1], C[2], A[4], A[3]],
            [C[2], C[3], A[5], A[4]],
        ]
    )
q.extend(bridge)
q = np.array(q)
assert len(edges(q)) == 0
p = np.vstack([head, body])
# Match the neck cross-section to the clavicles before local relaxation.
neck = np.clip((-p[:off, 1] - 8.6) / 4.4, 0, 1) * np.clip((9 - p[:off, 2]) / 4, 0, 1)
p[:off] *= 1 - neck[:, None] * [0.154, 0, 0.12]
links = np.concatenate([q[:, [j, (j + 1) % 4]] for j in range(4)])
mat = coo_matrix((np.ones(len(links)), links.T), shape=(len(p),) * 2).tocsr()
active = np.union1d(a, c + off)
strength = np.zeros(len(p))
for value in [1, 0.73, 0.39, 0.16]:
    strength[active] = np.maximum(strength[active], value)
    active = np.unique(mat[active].indices)
for _ in range(14):
    p += 0.54 * strength[:, None] * ((mat @ p) / np.maximum(1, mat.sum(1).A) - p)
# Unfold the two tightly pinched lip commissures.
corners = (
    (abs(abs(p[:, 0]) - 2.2) < 0.08)
    & (abs(p[:, 1] + 7.08) < 0.11)
    & (abs(p[:, 2] - 9) < 0.14)
)
for _ in range(2):
    p[corners] += 0.43 * ((mat[corners] @ p) / mat[corners].sum(1).A - p[corners])
ids, q = np.unique(q, return_inverse=True)
q = q.reshape(-1, 4)
pts = list(p[ids])
src = [[int(i) if i < off else -1] * 4 for i in ids]
skin_count = len(q)
# Split mixed teeth, tongue and eyeball polygons into quads once.
index = {}
extra = []


def vertex(indices):
    key = tuple(sorted(indices))
    if key not in index:
        index[key] = len(pts)
        pts.append(p[list(key)].mean(0))
        src.append(list(key) + [-2] * (4 - len(key)))
    return index[key]


for poly in hf[14034:24692]:
    corners = [v[0] - 1 for v in poly]
    center = vertex(corners)
    for j, k in enumerate(corners):
        extra.append(
            [
                vertex([k]),
                vertex([k, corners[(j + 1) % len(corners)]]),
                center,
                vertex([corners[j - 1], k]),
            ]
        )
q = np.vstack([q, extra]).astype("i")
p = np.array(pts)
src = np.array(src)
valid = src >= 0
sid = src[:, 0]
headmask = sid >= 0
# Boundary of the tongue is identified from its connected component.
from scipy.sparse.csgraph import connected_components

indices = np.concatenate([q[:, [j, (j + 1) % 4]] for j in range(4)])
_, components = connected_components(
    coo_matrix((np.ones(len(indices)), indices.T), shape=(len(p),) * 2), directed=False
)
for key in np.unique(components):
    sel = components == key
    if sel.sum() > 450:
        print(
            "component", key, sel.sum(), sid[sel].min(), sid[sel].max(), p[sel].mean(0)
        )
deltas = {}


def transfer(vec):
    result = np.zeros_like(p)
    for j in range(4):
        use = valid[:, j]
        result[use] += vec[src[use, j]]
    return result / np.maximum(1, valid.sum(1)[:, None])


for obj in sorted(Path("local/ict").glob("*.obj")):
    name = obj.stem.replace("_L", "Left").replace("_R", "Right")
    if name.startswith(("generic", "Pupil", "cheekRaiser")):
        continue
    raw = obj.read_bytes()
    assert b"Permission is hereby granted" in raw[:3000]
    data = np.array(
        [l.split()[1:4] for l in raw.splitlines() if l.startswith(b"v ")], float
    )
    diff = data - H
    diff[np.linalg.norm(diff, axis=1) < 0.00045] = 0
    delta = transfer(diff) * np.clip((p[:, 1, None] + 13) / 4, 0, 1)
    for both in ["browInnerUp", "cheekPuff"]:
        if name.startswith(both):
            name = both
    deltas[name] = deltas.get(name, 0) + delta
assert len(deltas) == 51
tongue = (sid >= 14062) & (sid < 17039)
deltas["tongueOut"] = (
    tongue[:, None] * np.clip((p[:, 2, None] - 4) / 4, 0, 1) * [0, -0.55, 2.1]
)
print("master", len(p), len(q), skin_count, len(edges(q)))
np.savez_compressed(
    "assets/master.npz",
    p=p.astype("f"),
    q=q,
    source=sid.astype("i"),
    shell=skin_count,
    components=components,
    names=list(deltas),
    delta=np.round(np.array(list(deltas.values())) * 3000).astype("i2"),
)
