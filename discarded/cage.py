"""Fixed production cage. Only offsets and skinning vary with the character."""

from pathlib import Path

import numpy as np
from scipy.interpolate import LinearNDInterpolator

from mesh import export, rgb
from portrait import portrait
from rig_checks.weights import rig
import atlas
from atlas import LOOKUP, UV, CORNERS, bake

with np.load(Path(__file__).parent / "assets/master.npz") as data:
    REST = data["p"]
    Q = data["q"]
    SOURCE = data["source"]
    COMP = data["components"]
    DELTA = data["delta"]
    NAMES = list(data["names"])
    SHELL = int(data["shell"])


def diagonal_score(quad):
    a, b, c, d = REST[quad].transpose(1, 0, 2)
    n = np.cross(b - a, c - a)
    m = np.cross(c - a, d - a)
    return (n * m).sum(1) / (np.linalg.norm(n, axis=1) * np.linalg.norm(m, axis=1))


from reduction import reduce_head

MASTER_Q, MASTER_SHELL = Q, SHELL
keep, Q, CORNERS = reduce_head(Q, CORNERS, REST, UV, SHELL)
SHELL = int((keep < MASTER_SHELL).sum())
atlas_ids, inverse = np.unique(CORNERS, return_inverse=True)
CORNERS = inverse.reshape(-1, 4).astype("i")
UV = UV[atlas_ids]
LOOKUP = LOOKUP[atlas_ids]
alt = np.roll(Q, 1, axis=1)
tri = np.where((diagonal_score(alt) > diagonal_score(Q))[:, None], alt, Q)
F = np.vstack([tri[:, [0, 1, 2]], tri[:, [0, 2, 3]]])


aligned = np.where(
    (tri[:, 0] != Q[:, 0])[:, None], np.roll(CORNERS, 1, axis=1), CORNERS
)
TF = np.vstack([aligned[:, [0, 1, 2]], aligned[:, [0, 2, 3]]])
assert np.array_equal(LOOKUP[TF], F)


def fall(d):
    return np.clip(1 - abs(d), 0, 1)


def smooth(d):
    t = np.clip(d, 0, 1)
    return t * t * (3 - 2 * t)


def sculpt():
    # Profile planes on one side. These positions define a morph on the existing loops.
    x, y, z = REST.T
    a = abs(x)
    planes = [
        (0, 10, 6.8),
        (4, 9, 6.4),
        (8, 9, 1),
        (0, 6, 9.2),
        (4.6, 5.6, 8.6),
        (6.2, 5, 6.6),
        (8, 5, 2),
        (0, 2.15, 9.58),
        (1.3, 2, 9.39),
        (4.1, 2.65, 8.98),
        (6, 1.88, 6.68),
        (8, 2, 2.4),
        (0, 0.5, 9.9),
        (0.58, 0.2, 9.8),
        (1.47, 0.2, 8.55),
        (5.16, 0.32, 7.44),
        (7.4, 0.4, 3.54),
        (0, -2.98, 11.89),
        (0.68, -3, 11.79),
        (1.47, -3.74, 9.84),
        (1.41, -1.19, 8.48),
        (3.3, -1.3, 8.44),
        (5.34, -1.45, 8.31),
        (7.35, -1.87, 4.11),
        (0, -4.3, 11.7),
        (1.6, -4.6, 9.94),
        (2.62, -5.8, 9.21),
        (4.95, -4.66, 7.22),
        (6.91, -4, 3.7),
        (0, -5.73, 10.52),
        (2.54, -7.16, 9.08),
        (4.32, -7, 7.52),
        (6.25, -7.8, 3.35),
        (0, -8.42, 9.57),
        (1.61, -8.48, 9.42),
        (3.65, -8.88, 7.15),
        (5.27, -9, 4.14),
        (0, -9.72, 10),
        (1.32, -9.72, 9.9),
        (2.51, -10.5, 8.32),
        (0, -11.39, 9.09),
        (1.1, -11.3, 8.89),
        (4, -11, 5),
        (8, -9, 1),
    ]
    pts = np.array(planes)
    tz = LinearNDInterpolator(pts[:, :2], pts[:, 2])(a, y)
    face = (SOURCE >= 0) & (SOURCE < 9409)
    area = face * smooth((z - 2.9) / 3) * smooth((y + 11.3) / 1.25)
    eye = smooth((2.62 - abs(a - 3.17)) / 0.96) * smooth((1.89 - abs(y + 0.1)) / 0.94)
    lips = smooth((3.15 - a) / 0.86) * smooth((1.62 - abs(y + 7.02)) / 0.78)
    nose = smooth((2.12 - a) / 0.82) * smooth((1.69 - abs(y + 4.16)) / 0.8)
    m = area * (1 - np.maximum.reduce([eye, lips, nose]))
    d = np.zeros_like(REST)
    d[:, 2] = (
        np.clip(np.nan_to_num(tz - z), -0.84, 0.65)
        * m
        * 0.66
        * smooth((abs(y) - 0.6) / 1.65)
    )
    d[:, 0] = (
        x
        * (-0.096 * fall((y + 10.56) / 2.42) + 0.014 * fall((y + 1.86) / 3.45))
        * smooth((y + 13) / 3)
    )
    d[:, 1] = -0.24 * fall(a / 2.8) * fall((y + 10.92) / 1.65)
    # Reduce the projection of the nasal bridge and compress the mid-face.
    d[:, 2] -= 1.03 * smooth((z - 8.86) / 2.62) * smooth((5.94 - abs(y)) / 1.52)
    d[:, 1] += np.interp(
        y, [-16, -12, -7, -4, 0, 5, 9], [0, 0.48, 0.62, 0.54, 0, 0.18, 0]
    )
    d[:, 0] += (
        np.sign(x)
        * np.interp(
            y, [-12, -10, -8, -5, -2, 2, 4], [0, -0.21, -0.27, -0.23, -0.03, 0, 0]
        )
        * smooth((a - 2.54) / 2.7)
    )
    # Cut a diagonal between each cheek apex and the corner of the mouth.
    diagonal = a - (2.65 + 0.74 * (y + 6.82))
    panel = (
        smooth((y + 9.2) / 1.7) * smooth((-y - 1.54) / 1.27) * smooth((z - 2.4) / 2.5)
    )
    d[:, 2] += panel * (
        0.14 * fall(diagonal / 1.81) - 0.18 * fall((diagonal - 1.83) / 1.8)
    )
    # Bridge flanks, short tip and planar chin pad.
    d[:, 2] += (
        0.22
        * fall((a - 0.49) / 0.58)
        * smooth((z - 8.72) / 1.39)
        * fall((y + 1.88) / 2.64)
    )
    d[:, 2] += (
        0.21
        * fall((a - 1.02) / 1.28)
        * fall((y + 10.02) / 1.44)
        * smooth((z - 7) / 1.51)
    )
    d[:, 1] += 0.28 * fall((y + 7.37) / 2.86) * smooth((z - 5) / 1.6)
    # Turn down the tip, bring in the alae and taper the mandibular angle.
    nasal = (
        smooth((z - 8.43) / 1.06)
        * smooth((3.48 - a) / 1.67)
        * smooth((2.06 - abs(y + 3.77)) / 1.03)
    )
    d[:, 0] -= 0.097 * x * nasal
    d[:, 1] -= 0.27 * nasal * smooth((z - 9.5) / 1.63)
    d[:, 2] -= 0.045 * nasal
    d[:, 1] += 0.83 * fall((y + 11.25) / 4.08) * smooth((z - 3) / 3.5)
    d[:, 2] -= 0.35 * fall((y + 10) / 2.28) * smooth((z - 7.49) / 1.29)
    d[:, 1] -= 0.44 * fall((y - 2.04) / 1.95) * smooth((z - 4) / 1.72)
    d[:, 1] += 0.2 * fall((y + 7.16) / 1.99) * smooth((z - 6) / 2)
    d[:, 0] -= 0.046 * x * smooth((y + 13) / 4) * smooth((-y - 4.2) / 3.4)
    # Narrow dorsal plane, rising to a short projecting tip. Let the
    # nostril rings move as a unit to retain the alar opening.
    bridge = (
        smooth((z - 8.2) / 1.5) * smooth((y + 3.65) / 1.7) * smooth((0.95 - y) / 1.4)
    )
    d[:, 2] -= bridge * (0.22 + 0.24 * smooth((a - 0.35) / 0.62))
    tip = (
        smooth((z - 9.4) / 1.99)
        * smooth((y + 4.95) / 1.21)
        * smooth((-y - 1.42) / 1.64)
    )
    d[:, 1] += 0.32 * tip
    d[:, 2] += 0.16 * tip
    # Fair the transfer close to the tight alar loops, without changing the neutral mesh.
    return d


PLANES = sculpt()
from scipy.sparse import coo_matrix

pairs = np.vstack([MASTER_Q[:MASTER_SHELL, [i, (i + 1) % 4]] for i in range(4)])
cut = pairs.max() + 1
average = coo_matrix((np.ones(len(pairs)), pairs.T), shape=(cut, cut)).tocsr()
average = average.multiply(1 / np.maximum(1, average.sum(1).A)).tocsr()


def fair_alar_offsets(d):
    x, y, z = REST[:cut].T
    zone = (
        smooth((1.46 - abs(abs(x) - 1.71)) / 0.69)
        * smooth((1.63 - abs(y + 3.83)) / 0.67)
        * smooth((z - 7) / 1.35)
    )[:, None]
    for _ in range(10):
        d[:cut] += 0.56 * zone * (average @ d[:cut] - d[:cut])


fair_alar_offsets(PLANES)


def cheek_planes():
    x, y, z = REST.T
    a = abs(x)
    u = a + np.sign(x) * PLANES[:, 0]
    v = y + PLANES[:, 1]
    # The front plane turns into the temple along the descending malar ridge.
    ridge = np.interp(v, [-8, -6, -4, -2, 0], [2.8, 3.55, 4.65, 5.18, 5.24])
    plane = 8.87 - 0.28 * (u - 2.35) + 0.085 * (v + 3) - 1.07 * np.maximum(u - ridge, 0)
    weight = (
        smooth((a - 1.7) / 1.35)
        * smooth((z - 3.7) / 2.5)
        * smooth((-v - 0.92) / 1.45)
        * smooth((v + 7.2) / 2.25)
    )
    weight *= smooth((6.9 - a) / 1.2) * (COMP == 0)
    d = np.zeros_like(REST)
    d[:, 2] = weight * 0.78 * np.clip(plane - z - PLANES[:, 2], -0.88, 0.55)
    d[:, 0] = (
        -0.058
        * x
        * smooth((a - 4.4) / 2.6)
        * smooth((-y + 0.15) / 2.75)
        * smooth((y + 9) / 3)
        * smooth((z + 2) / 4)
    )
    for _ in range(2):
        d[:cut] = 0.68 * d[:cut] + 0.32 * (average @ d[:cut])
    return d


CHEEK = cheek_planes()


FIT_PATH = Path(__file__).parent / "local/hero/fit.npy"


def deform(cfg):
    def val(k, d=50):
        return cfg.get(k, d) * 0.01 - 0.5

    p = REST.copy()
    x, y, z = REST.T
    a = abs(x)
    style = val("Stylize", 95) + 0.5
    hd = smooth((y + 16) / 5)
    front = smooth((z - 3.3) / 2)
    eye = (
        smooth((3.34 - abs(a - 3.18)) / 1.54)
        * smooth((2.7 - abs(y + 0.12)) / 1.39)
        * front
    )
    nose = fall(x / 2.54) * fall((y + 3.56) / 3.29) * front
    mouth = smooth((4.1 - a) / 1.53) * smooth((2.35 - abs(y + 7)) / 1.24) * front
    p += PLANES * style
    # Rest the upper lids over the irises. Preserve the eyeball radius.
    lid = (SOURCE >= 0) & (SOURCE < 9409)
    p[:, 1] -= 0.078 * style * eye * lid * smooth((y + 0.25) / 0.44)
    p[:, 1] += 0.195 * style * mouth * fall((a - 2.49) / 1.29)
    p[:, 0] += (
        np.sign(x)
        * eye
        * (
            np.clip(a - 3.16, -1.36, 1.36) * (0.277 * style + 0.32 * val("Eye size"))
            + val("Spacing") * 0.84
        )
    )
    p[:, 1] += eye * (
        np.clip(y + 0.12, -0.59, 0.61)
        * (0.29 * style + 0.36 * val("Eye size") + 0.5 * val("Openness"))
        + (a - 3.15) * (0.015 * style + 0.18 * val("Tilt", 65))
    )
    p[:, 1] += (
        front * fall((y - 2.28) / 1.33) * fall((a - 3) / 3) * val("Brow height") * 1.22
    )
    p[:, 0] += x * (
        0.41 * val("Nose width", 56) * nose
        + (0.36 * val("Lip width", 36) - 0.075 * style) * mouth
    )
    p[:, 1] += (
        -val("Nose length") * 1.6 * nose
        - mouth * val("Mouth height") * 0.95
        + (y + 7) * mouth * val("Fullness", 72) * 0.42
    )
    p[:, 2] += 0.45 * nose * val("Nose length") + 0.88 * front * fall(
        (a - 4.67) / 2
    ) * fall((y + 2) / 2) * val("Cheeks")
    # Relax offset gradients, keeping the sculpted planes and the native lid edges.
    offset = p[:cut] - REST[:cut] - PLANES[:cut] * style
    for _ in range(4):
        offset = 0.46 * offset + 0.54 * (average @ offset)
    p[:cut] = REST[:cut] + offset + PLANES[:cut] * style
    p[:, 0] += (
        x * hd * (0.21 * val("Width") + 0.27 * val("Jaw", 46) * fall((y + 8.3) / 3.95))
    )
    p[:, 0] += (
        x
        * (
            0.23 * val("Waist") * fall((y + 50) / 13)
            + 0.23 * val("Hips") * fall((y + 74) / 26)
        )
        * (a < 20)
    )
    p[:, 0] += x * 0.19 * val("Shoulders") * smooth((a - 6) / 9) * smooth((y + 79) / 25)
    # Follow the scan's upper lid falloff to give the moving rim relief
    # without enlarging the eyeball or pushing the lower orbital wall.
    upper = (
        np.maximum(
            -DELTA[NAMES.index("eyeBlinkLeft"), :, 1].astype(float),
            -DELTA[NAMES.index("eyeBlinkRight"), :, 1].astype(float),
        )
        / 3000
    )
    ridge = smooth((upper - 0.08) / 0.68) * lid * eye
    p[:, 2] += style * (0.255 * ridge - 0.075 * eye * lid * fall((y - 1.06) / 0.38))
    # Carry the outer corner higher than the tear duct.
    p[:, 1] += style * 0.18 * eye * smooth((a - 2.8) / 1.65)
    # Fit the profile as a continuous depth field, including teeth and tongue.
    depth = np.interp(
        y,
        [-14, -11, -9, -7, -5.7, -4, 0, 4],
        [0, 0.43, 0.76, 0.84, 0.73, 0.04, 0.03, 0],
    )
    p[:, 2] -= style * depth * smooth((z - 3) / 4)
    p[:, 0] += (
        style
        * x
        * 0.075
        * smooth((y + 6) / 4)
        * smooth((5 - y) / 3)
        * smooth((z - 5) / 2)
    )
    p[:, 1] += (
        style
        * 0.73
        * smooth((a - 6.6) / 1.4)
        * smooth((y + 10) / 5)
        * smooth((4 - y) / 4)
    )
    # Broad cheek surface between the orbital rim and the mandibular angle.
    # Use the same neutral landmarks for every identity so user edits stay additive.
    p += style * CHEEK
    cheek_mask = (
        smooth((a[:cut] - 1.45) / 1.55)
        * smooth((z[:cut] - 2.75) / 3.25)
        * smooth((-y[:cut] - 1.15) / 1.05)
        * smooth((y[:cut] + 8.45) / 2.4)
    )
    cheek_mask *= 1 - smooth((3.75 - a[:cut]) / 1.35) * smooth((-y[:cut] - 5.3) / 0.85)
    for _ in range(5):
        p[:cut] += (0.4 * style * cheek_mask[:, None]) * (average @ p[:cut] - p[:cut])
    # Pull the jaw corners inward below the mouth. Raise the side of
    # the mandible while keeping the chin pad and lower lip independent.
    angle = (
        style
        * smooth((a - 1.7) / 2.45)
        * smooth((-y - 6.4) / 3.55)
        * smooth((y + 12.6) / 2.6)
        * smooth((z + 2) / 3.5)
    )
    p[:, 0] -= 0.115 * angle * x
    p[:, 1] += 0.4 * angle
    pad = (
        style
        * smooth((-y - 8.5) / 1.8)
        * smooth((y + 12.4) / 1.45)
        * smooth((z - 6) / 2.5)
    )
    p[:, 2] -= pad * (0.14 + 0.23 * smooth((a - 1.25) / 1.6))
    p[:, 1] -= 0.19 * pad * smooth((2.75 - a) / 1.7)
    # Relax abrupt changes along the underside, excluding the lip seam.
    contour = (
        style
        * smooth((-y[:cut] - 7.75) / 1.6)
        * smooth((y[:cut] + 12.3) / 1.8)
        * smooth((z[:cut] - 1.8) / 3.6)
    )
    for _ in range(4):
        p[:cut] += 0.32 * contour[:, None] * (average @ p[:cut] - p[:cut])
    # Fair the welded transition with its original connectivity.
    influence = (smooth((y[:cut] + 20) / 4) * smooth((-y[:cut] - 11.6) / 2.2))[:, None]
    for _ in range(5):
        p[:cut] += 0.32 * influence * (average @ p[:cut] - p[:cut])
    p[:, 0] *= 1 - 0.105 * style * smooth((y + 22) / 6) * smooth((-y - 9) / 3)
    # Recess the upper throat behind the chin, fading into the clavicles.
    throat = smooth((-y - 9.6) / 3.8) * smooth((y + 24) / 8) * smooth((8 - a) / 3)
    p[:, 2] -= style * throat * (0.73 + 0.75 * smooth((z + 3) / 6))
    Y = cfg.get("Height", 50) * 0.4 + 138
    p[:, 1] += Y + np.minimum(y + 16, 0) * ((Y - 16) / 143.676 - 1)
    p[:, 1] -= 2.1 * smooth((y + 22) / 10.5)
    strength = np.clip(float(cfg.get("Surface fit", 0)), 0, 100)
    if strength:
        delta = np.load(FIT_PATH, allow_pickle=False)
        if delta.shape != p.shape or not np.isfinite(delta).all():
            raise ValueError(
                "Rebuild the local surface fit with python -m author.align"
            )
        p += delta * (strength / 100)
    return p, Y - 2.1


class Surface:
    def __init__(self, p, c, f, uv, png, weights=None):
        self.p, self.c, self.f, self.uv, self.png = p, c, f, uv, png
        if weights is not None:
            self.weights = tuple(w[LOOKUP] for w in weights)

    def arrays(self):
        p, f = self.p, self.f
        n = np.zeros_like(p)
        v = p[f]
        fn = np.cross(v[:, 1] - v[:, 0], v[:, 2] - v[:, 0])
        for i in f.T:
            np.add.at(n, i, fn)
        l = np.linalg.norm(n, axis=1)
        n[l < 1e-9] = [0, 0, 1]
        n /= np.linalg.norm(n, axis=1)[:, None]
        c = self.c
        if hasattr(self, "weights"):
            p, c, n, f = p[LOOKUP], c[LOOKUP], n[LOOKUP], TF
        return (
            p,
            c.clip(0, 1),
            f,
            n,
            np.full(len(p), "skin"),
            np.full(len(p), "Head"),
        )


def jaw_motion(p, d):
    # The captured delta fades out halfway down the chin. Replace that
    # gradient with a hinge about the mandibular condyles in bind space.
    x, y, z = REST.T
    h = p[:, 1] - np.median((p[:, 1] - y)[abs(y) < 0.1]) + 3.6
    depth = p[:, 2] + 0.7
    angle = 0.245
    c, s = np.cos(angle), np.sin(angle)
    hinge = np.column_stack(
        [np.zeros(len(p)), (c - 1) * h - s * depth, s * h + (c - 1) * depth]
    )
    d *= 0.76
    # Translate the hinge forward slightly as it rotates. Let the throat
    # follow vertically while preserving clearance behind the jaw.
    hinge[:, 2] = (hinge[:, 2] + 0.65) * smooth((z - 3.1) / 5.8)
    lower = (
        np.maximum(smooth((-y - 7.25) / 1.45), smooth((-d[:, 1] - 0.9) / 1.4))
        * smooth((z - 1) / 4)
        * smooth((y + 17) / 4)
    )
    lower *= smooth((6.2 - abs(x)) / 2.8)
    lower[COMP != 0] = 0
    lower[(COMP >= 18) & (COMP <= 33)] = 1
    d[:] = d * (1 - lower[:, None]) + hinge * lower[:, None]


def expressions(cfg, p):
    # Preserve lid travel when the neutral eye opening changes.
    scale = (
        0.29 * cfg.get("Stylize", 95) / 100
        + 0.36 * (cfg.get("Eye size", 50) / 100 - 0.5)
        + 0.5 * (cfg.get("Openness", 50) / 100 - 0.5)
    )
    out = {}
    for name, v in zip(NAMES, DELTA):
        d = v.astype("f") / 3000
        if name == "jawOpen":
            jaw_motion(p, d)
        if name == "mouthClose":
            # This scan channel is a jaw-open corrective. Only retain
            # sub-millimetre lip contact when used as a standalone target.
            d *= 0.021
        if name == "tongueOut":
            # The scan's oral mesh also includes gingiva. Keep its outer
            # walls fixed and limit forward travel to the central pad.
            x, y, z = REST.T
            d *= (
                smooth((1.6 - abs(x)) / 0.85)
                * smooth((8.4 - z) / 1.4)
                * smooth((y + 8.4) / 0.8)
                * smooth((-y - 6.4) / 0.6)
                * 0.48
            )[:, None]
        if name.startswith("eyeBlink"):
            # The realistic rest pose lacks the upper-lid drop of the stylized sculpt.
            neutral = 1 - cfg.get("Stylize", 95) / 100
            travel = 1 + scale * 0.87 + max(0, scale - 0.32) * 0.36
            d[:, 1] *= travel * (1 + 0.145 * neutral * smooth((scale + 0.43) / 0.35))
        if name.startswith(("mouth", "jaw")):
            # Teeth move as rigid arches. The skin offsets inherited from
            # the face scan would otherwise crush individual incisors.
            for mask in dental_arches:
                src = p[mask]
                dst = src + d[mask]
                x = src - src.mean(0)
                left, _, right = np.linalg.svd(x.T @ (dst - dst.mean(0)))
                if np.linalg.det(left @ right) < 0:
                    left[:, -1] *= -1
                d[mask] = x @ left @ right + dst.mean(0) - src
            protect_lips(p, d)
        if name == "tongueOut":
            protect_lips(p, d)
        out[name] = d[LOOKUP]
    return out


dental_arches = [(COMP >= 2) & (COMP <= 17), (COMP >= 18) & (COMP <= 33)]
oral_faces = F[
    (COMP[F[:, 0]] <= 1)
    & (REST[F[:, 0], 1] < -2)
    & (REST[F[:, 0], 1] > -14)
    & (REST[F[:, 0], 2] > 1)
]


def protect_lips(p, d):
    # Project tiny collapsing triangles back toward their rest area.
    # Apply corrections on welded vertices before splitting UVs.
    def cross(v):
        return np.cross(v[:, 1] - v[:, 0], v[:, 2] - v[:, 0])

    minimum = 0.16 * np.linalg.norm(cross(p[oral_faces]), axis=1)
    for _ in range(8):
        v = (p + d)[oral_faces]
        normal = cross(v)
        size = np.linalg.norm(normal, axis=1)
        bad = size < minimum * 0.98
        if not bad.any():
            break
        a, b, c = v[bad].transpose(1, 0, 2)
        n = normal[bad] / np.maximum(size[bad, None], 1e-10)
        gradients = np.cross(np.stack([b - c, c - a, a - b], 1), n[:, None, :])
        step = (minimum[bad] - size[bad]) / np.maximum(
            (gradients**2).sum((1, 2)), 1e-10
        )
        np.add.at(d, oral_faces[bad], gradients * step[:, None, None] * 0.7)


def build(cfg, lod=0):
    p, Y = deform(cfg)
    bones, weights = rig(p, Y)
    x, y, z = REST.T
    a = abs(x)
    skin = rgb(cfg.get("skin", "eab39d"))
    c = np.tile(skin, (len(p), 1))
    uv = np.full((len(p), 2), 0.989)
    outer = (SOURCE >= 0) & (SOURCE < 14062)
    # Fade the projection laterally into a neutral border. Never sweep
    # the temple through the lip, jaw or white gutter of the source paint.
    rear = smooth((5 - z[outer]) / 4)
    uv[outer, 0] = 0.5 + np.where(x[outer] < 0, -1, 1) * (
        (1 - rear) * a[outer] / 20 + rear * 0.48
    )
    uv[outer, 1] = np.maximum(((12.5 - y[outer]) / 25).clip(0.115, 0.989), 0.115)
    blush = fall((y + 2.18) / 2.1) * fall((a - 4.5) / 2.5)
    c[outer] *= 1 - blush[outer, None] * [0, 0.18, 0.15]
    c[(SOURCE >= 11248) & (SOURCE < 14062)] = rgb("321525")
    c[(SOURCE >= 14062) & (SOURCE < 17039)] = rgb("ab4354")
    c[(SOURCE >= 17039) & (SOURCE < 21451)] = rgb("f5ded0")
    eyes = SOURCE >= 21451
    c[eyes] = 1
    uv[eyes, 0] = (508 + (x[eyes] - np.sign(x[eyes]) * 3.09) * 64) / 1024
    uv[eyes, 1] = np.clip(52 - y[eyes] * 64, 14, 101) / 1024

    body = y < -13.5
    uv[:, 0] *= 0.5
    uv[body, 0] = 0.75 + np.clip(x[body] / 88, -0.244, 0.244)
    uv[body, 1] = np.clip(1 + (y[body] + 16) / 76, 0.01, 0.989)
    uv[(y < -11.8) & (y > -16), 1] = 0.998
    # Darken the nasal underside and the posterior wall of the mouth.
    c *= (
        1
        - 0.38
        * (
            smooth((0.67 - abs(a - 0.98)) / 0.27)
            * smooth((0.72 - abs(y + 4.53)) / 0.37)
            * smooth((z - 9.1) / 0.68)
        )[:, None]
    )
    # Occlusion inside the nostril belongs to the folded-in surface.
    crease = smooth((0.95 - abs(a - 0.95)) / 0.51) * smooth(
        (0.82 - abs(y + 4.31)) / 0.47
    )
    c[outer] *= (
        1
        - 0.55
        * crease[outer]
        * smooth((10.54 - z[outer]) / 0.55)
        * smooth((z[outer] - 6.2) / 1.5)
    )[:, None]
    teeth = (COMP >= 2) & (COMP <= 33)
    c[teeth] *= (
        0.025 + 0.85 * smooth((z[teeth] - 7.8) / 1.4) * smooth((2.1 - a[teeth]) / 1.1)
    )[:, None]
    oral = (SOURCE >= 14062) & (SOURCE < 17039)
    c[oral] *= (0.08 + 0.46 * smooth((z[oral] - 5.6) / 3))[:, None]
    c[outer] *= (1 - 0.21 * fall((y[outer] + 10.92) / 2))[:, None]
    png = portrait(
        cfg.get("Brushwork", 64) / 100,
        cfg.get("Freckles", 32) / 100,
        cfg.get("iris", "4d8cb4"),
        cfg.get("Gaze", 37) / 100,
        cfg.get("Iris size", 57) / 100,
        cfg.get("Wrinkles", 20) / 100,
    )
    png = bake(
        png, uv[atlas.LOOKUP].astype("f").tobytes(), atlas_ids[TF].astype("i").tobytes()
    )
    from brows import eyebrows

    targets = expressions(cfg, p)
    meshes = {
        "Face": Surface(p, c, F, UV, png, weights),
        "Brows": eyebrows(Surface, p, REST, TF, LOOKUP, targets),
    }
    if cfg.get("cut", "Bare") != "Bare":
        from locks import hair

        meshes.update(hair(cfg, Y, Surface))
    return export(
        meshes,
        bones,
        lambda *_: targets,
        cfg.get("clip"),
        couple_jaw=True,
    )


def quad_obj(cfg):
    """Welded geometry in metres, with independent corner indices for UV seams."""
    p, _ = deform(cfg)
    out = ["# MetaArcane bind cage, metres, Y up"]
    used, compact = np.unique(Q, return_inverse=True)
    out.extend("v %.8f %.8f %.8f" % tuple(v) for v in p[used] * 0.01)
    out.extend("vt %.9f %.9f" % (u, 1 - v) for u, v in UV)
    for i, (face, tex) in enumerate(zip(compact.reshape(-1, 4) + 1, CORNERS + 1)):
        if i == 0:
            out.append("g Shell")
        if i == SHELL:
            out.append("g Details")
        out.append("f " + " ".join("%d/%d" % pair for pair in zip(face, tex)))
    return ("\n".join(out) + "\n").encode("ascii")
