"""Fit a smooth displacement field to the local Meshy head in glTF coordinates.
Run with python -m author.align. The field and source stay in local storage.
"""

from pathlib import Path
import json
import numpy as np
from scipy.spatial import cKDTree
from scipy.sparse import coo_matrix, eye
from scipy.sparse.linalg import spsolve
from scipy.ndimage import map_coordinates
from cage import REST, COMP, F, deform, smooth

out = Path("local/hero")
out.mkdir(parents=True, exist_ok=True)
b = Path("ref3dmodel/Betterapproach/face_aproximation.glb").read_bytes()
end = 20 + int.from_bytes(b[12:16], "little")
doc = json.loads(b[20:end])
node = next(n for n in doc["nodes"] if "mesh" in n)
prim = doc["meshes"][node["mesh"]]["primitives"][0]


def read(i, dim):
    a = doc["accessors"][i]
    v = doc["bufferViews"][a["bufferView"]]
    assert a["componentType"] == 5123 and not a.get("normalized")
    return np.ndarray(
        (a["count"], dim),
        "<u2",
        b,
        end + 8 + v.get("byteOffset", 0) + a.get("byteOffset", 0),
        strides=(v.get("byteStride", dim * 2), 2),
    )


ref = (
    read(prim["attributes"]["POSITION"], 3) * node["scale"]
    + node["translation"]
    - [0, 0.0133, 0]
) * (13.2 / 0.59)
tri = ref[read(prim["indices"], 1).reshape(-1, 3)]
# Uniform barycentric sampling for closest-surface correspondences.
rng = np.random.default_rng(73)


def sample(t, count):
    n = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])
    size = np.linalg.norm(n, axis=1)
    i = rng.choice(len(t), count, p=size / size.sum())
    w = rng.dirichlet(np.ones(3), count)
    return np.einsum("ij,ijk->ik", w, t[i]), n[i] / size[i, None]


cloud, norm = sample(tri, 300000)
tree = cKDTree(cloud)
p, h = deform({})
p = p.astype(float) - [0, h, 0]
f = F[(COMP[F[:, 0]] == 0) & (REST[F, 1].min(1) > -12)]
samples, _ = sample(p[f], 18000)
# Exclude cavities, the neck cut and the model's sculpted expression.
x, y, z = samples.T
ok = (y > -9.95) & (abs(x) < 9.65) & ~((abs(x) < 3.4) & (y < -4) & (z > 0) & (z < 8.05))
samples = samples[ok]


def protect(v):
    x, y, z = v.T
    eyes = smooth((2.8 - abs(abs(x) - 3.4)) / 1.15) * smooth((2.3 - abs(y)) / 1.1)
    lips = smooth((3.6 - abs(x)) / 1.1) * smooth((2 - abs(y + 6.1)) / 0.9)
    return 1 - 0.96 * np.maximum(eyes, lips) * smooth((z - 3.5) / 2)


def field(data, step):
    # Trilinear least-squares controls with a neighbour penalty, evaluated
    # as a cubic B-spline for continuous curvature across cell boundaries.
    count = int(np.ceil(28 / step)) + 1
    xyz = np.indices((2, 2, 2)).reshape(3, -1).T
    t = (samples + 14) / step
    base = np.floor(t).astype(int)
    ix = np.ravel_multi_index((base[:, None] + xyz).transpose(2, 0, 1), (count,) * 3)
    weights = np.prod(1 - abs(t[:, None] - base[:, None] - xyz), axis=2)
    A = coo_matrix(
        (weights.ravel(), (np.repeat(np.arange(len(ix)), 8), ix.ravel())),
        shape=(len(ix), count**3),
    ).tocsr()
    grid = np.arange(count**3).reshape((count,) * 3)
    edges = np.vstack(
        [
            np.stack(
                [
                    np.take(grid, range(count - 1), axis=i).ravel(),
                    np.take(grid, range(1, count), axis=i).ravel(),
                ],
                1,
            )
            for i in range(3)
        ]
    )
    L = coo_matrix(
        (
            np.tile([-1.0, 1.0], len(edges)),
            (np.repeat(np.arange(len(edges)), 2), edges.ravel()),
        ),
        shape=(len(edges), count**3),
    ).tocsr()
    M = A.T @ A + 2.8 * (L.T @ L) + 0.12 * eye(count**3)
    controls = spsolve(M.tocsc(), A.T @ data).reshape(count, count, count, 3)

    def evaluate(v):
        return np.stack(
            [
                map_coordinates(
                    controls[:, :, :, k],
                    ((v + 14) / step).T,
                    order=3,
                    prefilter=False,
                    mode="nearest",
                )
                for k in range(3)
            ],
            1,
        )

    def mirrored(v):
        m = np.array([-1, 1, 1])
        return 0.5 * (evaluate(v) + evaluate(v * m) * m)

    return mirrored


delta = np.zeros_like(p)
current = samples.copy()
head = p[:, 1] > -19
for step in (4, 3, 2.5, 2, 1.8):
    dist, index = tree.query(current)
    residual = cloud[index] - current
    residual *= np.minimum(1, 1.25 / np.maximum(dist, 0.001))[:, None]
    move = field(residual * protect(samples)[:, None], step)
    current += move(samples)
    delta[head] += move(p[head])
# Fade through the welded neck. Move the oral cavity and eyeballs with
# the surrounding volume, without reprojecting them onto external skin.
delta *= smooth((p[:, 1, None] + 18) / 8)
# Tangential registration from the residuals in the locked views.
# Nearest points alone slide down the ear rim and miss the lip corners.
x, y, z = (p + delta).T
ear = (
    smooth((abs(x) - 6.25) / 1.75)
    * smooth((5 - abs(y + 1.4)) / 2)
    * smooth((5 - abs(z + 1.4)) / 2)
)
delta[:, 1] += 0.66 * ear
delta[:, 2] -= 0.25 * ear
oral = (
    smooth((4.4 - abs(x)) / 2)
    * smooth((2.6 - abs(y + 6.1)) / 1.5)
    * smooth((z - 3) / 3)
)
delta[:, 2] -= 0.23 * oral
delta[:, 0] += 0.18 * x * oral
# Raise the submental plane and ease it into the throat. The scan ends
# here, so matching its open boundary directly would pinch the neck.
throat = (
    smooth((5.2 - abs(x)) / 3.2)
    * smooth((-y - 7.8) / 2.4)
    * smooth((y + 17) / 5)
    * smooth((z + 2) / 4)
    * smooth((7.4 - z) / 3.3)
)
delta[:, 1] += 0.88 * throat
delta[:, 2] -= 0.87 * throat
# Withhold a fresh area sample and follow the same barycentric material
# points through the deformation. Report one-way distances in millimetres.
target = cKDTree(sample(tri, 700000)[0])
v = p[f]
areas = np.linalg.norm(np.cross(v[:, 1] - v[:, 0], v[:, 2] - v[:, 0]), axis=1)
faces = f[rng.choice(len(f), 60000, p=areas / areas.sum())]
w = rng.dirichlet(np.ones(3), len(faces))


def points(mesh):
    return np.einsum("ij,ijk->ik", w, mesh[faces])


before = points(p)
x, y, z = before.T
front = (
    (abs(x) < 6.5)
    & (y > -9.95)
    & (y < 6)
    & (z > 5)
    & ~((abs(x) < 3.4) & (y < -4) & (z < 8.05))
)
for label, pts in [("original", before), ("fitted", points(p + delta))]:
    print(
        label,
        front.sum(),
        "face samples, median and p95 mm",
        np.percentile(target.query(pts[front])[0] * 10, [50, 95]),
    )
np.save(out / "fit.npy", delta.astype("f"))
print("max displacement cm", np.linalg.norm(delta, axis=1).max())
