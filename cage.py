"""Fixed production cage. Only offsets and skinning vary with the character."""

from pathlib import Path

import numpy as np
from scipy.interpolate import LinearNDInterpolator

from mesh import export, rgb
from portrait import portrait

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


alt = np.roll(Q, 1, axis=1)
tri = np.where((diagonal_score(alt) > diagonal_score(Q))[:, None], alt, Q)
F = np.vstack([tri[:, [0, 1, 2]], tri[:, [0, 2, 3]]])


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
            y, [-12, -10, -8, -5, -2, 2, 4], [0, -0.12, 0.37, 0.19, -0.07, 0, 0]
        )
        * smooth((a - 2.54) / 2.7)
    )
    # Cut a diagonal between each cheek apex and the corner of the mouth.
    diagonal = a - (2.65 + 0.74 * (y + 6.82))
    panel = (
        smooth((y + 9.2) / 1.7) * smooth((-y - 1.54) / 1.27) * smooth((z - 2.4) / 2.5)
    )
    d[:, 2] += panel * (
        0.29 * fall(diagonal / 1.52) - 0.4 * fall((diagonal - 1.83) / 1.48)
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
    return d


PLANES = sculpt()
from scipy.sparse import coo_matrix

pairs = np.vstack([Q[:SHELL, [i, (i + 1) % 4]] for i in range(4)])
cut = pairs.max() + 1
average = coo_matrix((np.ones(len(pairs)), pairs.T), shape=(cut, cut)).tocsr()
average = average.multiply(1 / np.maximum(1, average.sum(1).A)).tocsr()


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
    p[:, 0] += (
        np.sign(x)
        * eye
        * (
            np.clip(a - 3.16, -1.36, 1.36) * (0.228 * style + 0.32 * val("Eye size"))
            + val("Spacing") * 0.84
        )
    )
    p[:, 1] += eye * (
        np.clip(y + 0.12, -0.59, 0.61)
        * (0.39 * style + 0.36 * val("Eye size") + 0.5 * val("Openness"))
        + (a - 3.15) * (0.044 * style + 0.18 * val("Tilt", 65))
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
        x * hd * (0.21 * val("Width") + 0.27 * val("Jaw", 56) * fall((y + 8.3) / 3.95))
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
    Y = cfg.get("Height", 50) * 0.4 + 138
    p[:, 1] += Y + np.minimum(y + 16, 0) * ((Y - 16) / 143.676 - 1)
    return p, Y


def rig(p, Y):
    x, y, z = REST.T
    a = abs(x)
    bones = {}
    j = np.zeros((len(p), 4), int)
    w = np.zeros_like(j, float)
    w[:, 0] = 1

    def bone(name, parent, X, h, Z):
        bones[name] = (
            parent,
            [X, Y + h + min(h + 16, 0) * ((Y - 16) / 143.676 - 1), Z],
        )

    bone("Hips", None, 0, -74, 0)
    bone("Spine", "Hips", 0, -59, 1)
    bone("Chest", "Spine", 0, -39, 0)
    bone("Neck", "Chest", 0, -20, -2)
    bone("Head", "Neck", 0, -10, -1)

    def pair(m, k1, k2, t):
        j[m, 0] = list(bones).index(k1)
        j[m, 1] = list(bones).index(k2)
        w[m, 1] = smooth(t[m])
        w[m, 0] = 1 - w[m, 1]

    pair(y > -69, "Hips", "Spine", (y + 69) / 16)
    pair(y > -51, "Spine", "Chest", (y + 51) / 14)
    pair(y > -23, "Chest", "Neck", (y + 23) / 8)
    pair(y > -15, "Neck", "Head", (y + 15) / 5)
    for sign, S in [(-1, "R"), (1, "L")]:
        arm = (x * sign > 14) & (y > -70) & (a > 15 + np.clip((-y - 29) * 0.47, 0, 14))
        leg = (x * sign > 0) & (y < -68) & ~arm
        bone("UpperArm" + S, "Chest", sign * 17.5, -25, -1)
        bone("Forearm" + S, "UpperArm" + S, sign * 31, -44, 4)
        bone("Hand" + S, "Forearm" + S, sign * 42, -55, 16)
        bone("Thigh" + S, "Hips", sign * 9, -75, 0)
        bone("Shin" + S, "Thigh" + S, sign * 15, -113, -1)
        bone("Foot" + S, "Shin" + S, sign * 22, -151, -4)
        pair(arm, "Chest", "UpperArm" + S, (a - 14) / 8)
        pair(arm & (a > 25), "UpperArm" + S, "Forearm" + S, (a - 26) / 9)
        pair(arm & (a > 37), "Forearm" + S, "Hand" + S, (a - 37) / 6)
        pair(leg, "Hips", "Thigh" + S, (-y - 68) / 15)
        pair(leg & (y < -103), "Thigh" + S, "Shin" + S, (-y - 106) / 13)
        pair(leg & (y < -143), "Shin" + S, "Foot" + S, (-y - 145) / 10)
    j[w == 0] = 0
    return bones, (j, w)


class Surface:
    def __init__(self, p, c, f, uv, png, weights=None):
        self.p, self.c, self.f, self.uv, self.png = p, c, f, uv, png
        if weights is not None:
            self.weights = weights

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
        return (
            p,
            self.c.clip(0, 1),
            f,
            n,
            np.full(len(p), "skin"),
            np.full(len(p), "Head"),
        )


def build(cfg, lod=0):
    p, Y = deform(cfg)
    bones, weights = rig(p, Y)
    x, y, z = REST.T
    a = abs(x)
    skin = rgb(cfg.get("skin", "edb59f"))
    c = np.tile(skin, (len(p), 1))
    uv = np.full((len(p), 2), 0.989)
    outer = (SOURCE >= 0) & (SOURCE < 14062)
    uv[outer, 0] = (0.5 + x[outer] / 20).clip(0.02, 0.98)
    uv[outer, 1] = np.maximum(
        ((12.5 - y[outer]) / 25).clip(0.115, 0.989), 0.989 * smooth((3 - z[outer]) / 4)
    )
    blush = fall((y + 2.18) / 2.1) * fall((a - 4.5) / 2.5)
    c[outer] *= (
        1
        + 0.57 * smooth((y[outer, None] + 12) / 1.5) * smooth((z[outer, None] - 1) / 3)
    ) * (1 - blush[outer, None] * [0, 0.2, 0.17])
    c[(SOURCE >= 11248) & (SOURCE < 14062)] = rgb("321525")
    c[(SOURCE >= 14062) & (SOURCE < 17039)] = rgb("ab4354")
    c[(SOURCE >= 17039) & (SOURCE < 21451)] = rgb("f5ded0")
    eyes = SOURCE >= 21451
    c[eyes] = 1
    uv[eyes, 0] = (508 + (x[eyes] - np.sign(x[eyes]) * 3.19) * 64) / 1024
    uv[eyes, 1] = np.clip(52 - y[eyes] * 64, 14, 101) / 1024

    body = y < -13.5
    uv[:, 0] *= 0.5
    uv[body, 0] = 0.75 + np.clip(x[body] / 88, -0.244, 0.244)
    uv[body, 1] = np.clip(1 + (y[body] + 16) / 76, 0.01, 0.989)
    uv[(y < -11.8) & (y > -16), 1] = 0.998
    # Darken the nasal underside and the posterior wall of the mouth.
    c *= (
        1
        - 0.89
        * (
            smooth((0.67 - abs(a - 0.98)) / 0.27)
            * smooth((0.72 - abs(y + 4.53)) / 0.37)
            * smooth((z - 9.1) / 0.68)
        )[:, None]
    )
    oral = (SOURCE >= 14062) & (SOURCE < 17039)
    c[oral] *= (0.08 + 0.46 * smooth((z[oral] - 5.6) / 3))[:, None]
    c[outer] *= (1 - 0.36 * fall((y[outer] + 10.92) / 2))[:, None]
    png = portrait(
        cfg.get("Brushwork", 64) / 100,
        cfg.get("Freckles", 32) / 100,
        cfg.get("iris", "4d8cb4"),
        cfg.get("Gaze", 34) / 100,
        cfg.get("Iris size", 40) / 100,
        cfg.get("Wrinkles", 20) / 100,
    )
    meshes = {"Face": Surface(p, c, F, uv, png, weights)}
    if cfg.get("cut", "Bob") != "Bare":
        from locks import hair

        meshes.update(hair(cfg, Y, Surface))
    return export(
        meshes,
        bones,
        lambda *_: {k: v.astype("f") / 3000 for k, v in zip(NAMES, DELTA)},
        cfg.get("clip"),
    )
