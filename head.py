from pathlib import Path
import json
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

b = Path("ref3dmodel/Betterapproach/Others/luisa_ref.glb").read_bytes()
end = 20 + int.from_bytes(b[12:16], "little")
d = json.loads(b[20:end])


def read(i, k):
    a = d["accessors"][i]
    v = d["bufferViews"][a["bufferView"]]
    return np.ndarray(
        (a["count"], k),
        "<u2",
        b,
        end + 8 + v["byteOffset"],
        strides=(v.get("byteStride", 2 * k), 2),
    )


node = d["nodes"][0]
p, ix = np.unique(read(0, 3), axis=0, return_inverse=True)
p = p * node["scale"] + node["translation"]
f = ix.ravel()[read(3, 1).reshape(-1, 3)]
n, l = connected_components(
    coo_matrix(
        (np.ones(f.size), (f.ravel(), np.roll(f, 1, 1).ravel())), shape=(len(p),) * 2
    ),
    directed=False,
)
print(len(p), n)
for i in np.argsort(-np.bincount(l))[:12]:
    v = p[l == i]
    print(i, len(v), v.min(0).round(3), v.max(0).round(3))
from scipy.optimize import milp, LinearConstraint

# Separate the lash strips attached to the lids along three-face edges.
from collections import defaultdict

links = defaultdict(list)
for i, t in enumerate(f):
    for a, b in zip(t, np.roll(t, 1)):
        links[tuple(sorted((a, b)))].append(i)
x, y = np.array([v for v in links.values() if len(v) == 2]).T
_, label = connected_components(
    coo_matrix((np.ones(len(x)), (x, y)), shape=(len(f),) * 2), directed=False
)
for part, size in enumerate(np.bincount(label)):
    if size in (62, 46):
        ids, rev = np.unique(f[label == part], return_inverse=True)
        f[label == part] = rev.reshape(-1, 3) + len(p)
        p = np.vstack([p, p[ids]])
        l = np.r_[l, np.full(len(ids), 4)]
# Pair adjacent faces globally, preferring planar rectangular patches.
adj = {}
pairs = []
quads = []
for i, face in enumerate(f):
    for a, b, c in [np.roll(face, j) for j in range(3)]:
        if (b, a) in adj:
            j, e = adj[b, a]
            pairs.append([i, j])
            quads.append([a, e, b, c])
        adj[a, b] = i, c
v = p[quads]


def unit(x):
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-10)


edges = unit(np.roll(v, -1, 1) - v)
near = np.roll(edges, 1, 1)
norm = unit(np.cross(near, edges))
quality = np.linalg.norm(norm.mean(1), axis=1)
cost = ((near * edges).sum(2) ** 2).mean(1) + 2 * (1 - quality)
cost[(norm[:, 1] * norm[:, 3]).sum(1) <= 0] += 20
A = coo_matrix(
    (np.ones(len(pairs) * 2), (np.ravel(pairs), np.repeat(np.arange(len(pairs)), 2))),
    shape=(len(f), len(pairs)),
)
from scipy.sparse import hstack, eye

# Hard pairing on the head. Penalize deviations from four incident quads.
ids = np.where(l[f[:, 0]] == 0)[0]
corners = np.array(quads)[:, [0, 2]]
D = coo_matrix(
    (np.ones(corners.size), (corners.ravel(), np.repeat(np.arange(len(quads)), 2))),
    shape=(len(p), len(quads)),
).tocsr()
vertices = np.unique(f[ids])
target = np.bincount(f[ids].ravel())[vertices] - 4
D = D[vertices]
I = eye(len(vertices))
B = hstack([A, coo_matrix((len(f), 2 * len(vertices)))])
lo = np.zeros(len(f))
lo[ids] = 1

res = milp(
    np.r_[cost - 1.35, np.full(2 * len(vertices), 0.55)],
    integrality=np.r_[np.ones(len(cost)), np.zeros(2 * len(vertices))],
    constraints=[
        LinearConstraint(B, lo, 1),
        LinearConstraint(hstack([D, I * 0, I * 0]), -np.inf, target + 1),
        LinearConstraint(hstack([D, I, -I]), target, target),
    ],
)
assert res.success
take = res.x[: len(cost)] > 0.5
faces = np.array(quads)[take].tolist() + f[A @ take.astype(float) == 0].tolist()
print(sum(take), len(faces) - sum(take))
groups = {name: [] for name in ["Head", "Eye L", "Eye R", "Brow L", "Brow R", "Lashes"]}
for face in faces:
    i = l[face[0]]
    if i != 2:
        groups[{0: "Head", 1: "Eye R", 3: "Eye L", 4: "Lashes"}[i]].append(face)
skin = p[f[l[f[:, 0]] == 0]]


def depth(x, y):
    a, b, c = skin.transpose(1, 0, 2)
    u, v = b - a, c - a
    den = u[:, 0] * v[:, 1] - u[:, 1] * v[:, 0]
    den[abs(den) < 1e-10] = np.nan
    s = ((x - a[:, 0]) * v[:, 1] - (y - a[:, 1]) * v[:, 0]) / den
    t = ((y - a[:, 1]) * u[:, 0] - (x - a[:, 0]) * u[:, 1]) / den
    return (a[:, 2] + s * u[:, 2] + t * v[:, 2])[
        (s >= 0) & (t >= 0) & (s + t <= 1)
    ].max()


for sign, label in [(1, "Brow L"), (-1, "Brow R")]:
    start = len(p)
    for j, (x, y, w) in enumerate(
        [
            (0.05, 0.058, 0.006),
            (0.06, 0.065, 0.017),
            (0.095, 0.073, 0.019),
            (0.143, 0.09, 0.019),
            (0.19, 0.106, 0.017),
            (0.216, 0.111, 0.014),
            (0.242, 0.103, 0.01),
            (0.274, 0.082, 0.002),
        ]
    ):
        for k, (dy, z) in enumerate(
            [(-1, 0.002), (-0.38, 0.011), (0.6, 0.009), (1, 0.002), (0, -0.003)]
        ):
            yy = y + w * dy
            p = np.vstack([p, [sign * x, yy, depth(sign * x, yy) + z]])
            if j:
                a = start + 5 * j + k
                b = start + 5 * j + (k + 1) % 5
                groups[label].append([a - 5, a, b, b - 5][::sign])
    for offset, direction in [(0, -sign), (35, sign)]:
        groups[label].append(
            list(range(start + offset, start + offset + 5))[::direction]
        )
from topology import eye, loops, regions, relax_temples

relax_temples(p, groups["Head"])

for side in (-1, 1):
    p, groups["Head"] = eye(p, groups["Head"], side)
rings = loops(p, groups["Head"])
rings = [r for r in rings if len(r) > 30]
assert len(rings) >= 3
colors = regions(p, groups["Head"])
out = Path("local/luisa")
out.mkdir(exist_ok=True, parents=True)
(out / "head.json").write_text(
    json.dumps(
        dict(points=p.round(7).tolist(), groups=groups, colors=colors, rings=rings)
    )
)
